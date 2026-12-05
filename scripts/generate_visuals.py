"""Generate publication-grade side-by-side qualitative comparison figures and quantitative summary plots."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_metrics import decode_imagenets_mask
from evaluate_results import DIFFICULT_COLUMNS, MODEL_DISPLAY_NAMES


def make_error_overlay(
    img_rgb: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """
    Create RGB error visualization:
      - Bright Green (46, 204, 113): True Positive (correctly retained FG)
      - Crimson Red (231, 76, 60): False Negative (incorrectly removed FG)
      - Electric Blue/Cyan (0, 174, 255): False Positive (incorrectly retained BG)
      - Neutral Gray tint: Ignore boundary pixels (ImageNet-S label 1000)
      - Dimmed original image on True Negative BG
    """
    base = (img_rgb.astype(np.float32) * 0.30).copy()
    tp = pred_mask & gt_mask & valid_mask
    fn = (~pred_mask) & gt_mask & valid_mask
    fp = pred_mask & (~gt_mask) & valid_mask
    ign = ~valid_mask

    colors = np.zeros_like(base)
    colors[tp] = [46, 204, 113]
    colors[fn] = [231, 76, 60]
    colors[fp] = [0, 174, 255]
    colors[ign] = [120, 120, 120]

    active = tp | fn | fp | ign
    out = base.copy()
    out[active] = 0.25 * img_rgb.astype(np.float32)[active] + 0.75 * colors[active]
    return np.clip(out, 0, 255).astype(np.uint8)


def render_example_panel(
    mrow: pd.Series,
    model_tags: List[str],
    per_img_lookup: Dict[Tuple[str, str], pd.Series],
    output_root: Path,
    out_path: Path,
    category_tag: str,
) -> None:
    img_id = str(mrow["image_id"])
    img_bgr = cv2.imread(str(mrow["image_path"]), cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    gt_bgr = cv2.imread(str(mrow["mask_path"]), cv2.IMREAD_COLOR)
    gt_ids = decode_imagenets_mask(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB))
    cid = int(mrow["class_id"])
    gt_fg = gt_ids == cid
    valid = gt_ids != 1000
    other_fg = (gt_ids > 0) & (gt_ids != 1000) & (gt_ids != cid)

    # Color GT visualization: white=target FG, orange=other category FG, dark gray=ignore, black=BG
    gt_vis = np.zeros((h, w, 3), dtype=np.uint8)
    gt_vis[~valid] = [80, 80, 80]
    gt_vis[other_fg] = [230, 126, 34]
    gt_vis[gt_fg] = [255, 255, 255]

    gt_extracted = np.zeros_like(img_rgb)
    gt_extracted[gt_fg] = img_rgb[gt_fg]

    boxes = json.loads(mrow["boxes_xyxy_json"])

    n_cols = max(4, len(model_tags))
    fig_w = max(18.0, 2.55 * n_cols)
    fig_h = 11.2
    fig, axes = plt.subplots(4, n_cols, figsize=(fig_w, fig_h), dpi=150)

    # Clear unused axes cleanly
    for r in range(4):
        for c in range(n_cols):
            axes[r, c].axis("off")

    # Row 0: Original, BBox, GT Mask, GT FG + Error Legend
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title("1. Original Image", fontsize=9, fontweight="bold")

    axes[0, 1].imshow(img_rgb)
    for bx1, by1, bx2, by2 in boxes:
        rect = patches.Rectangle(
            (bx1, by1), bx2 - bx1, by2 - by1, linewidth=2.2, edgecolor="#00ff66", facecolor="none"
        )
        axes[0, 1].add_patch(rect)
    axes[0, 1].set_title(f"2. BBox Prompt ({len(boxes)} box)", fontsize=9, fontweight="bold")

    axes[0, 2].imshow(gt_vis)
    axes[0, 2].set_title("3. GT Mask\n(White=Target, Orange=Other, Gray=Ign)", fontsize=8.5, fontweight="bold")

    axes[0, 3].imshow(gt_extracted)
    axes[0, 3].set_title("4. GT Extracted FG", fontsize=9, fontweight="bold")

    if n_cols > 4:
        legend_ax = axes[0, 4]
        legend_handles = [
            patches.Patch(color=(46 / 255, 204 / 255, 113 / 255), label="TP: Correct FG"),
            patches.Patch(color=(231 / 255, 76 / 255, 60 / 255), label="FN: Lost FG"),
            patches.Patch(color=(0 / 255, 174 / 255, 255 / 255), label="FP: BG Leakage"),
            patches.Patch(color=(120 / 255, 120 / 255, 120 / 255), label="Ignore (1000)"),
        ]
        legend_ax.legend(handles=legend_handles, loc="center", fontsize=8, frameon=True, title="Error Key", title_fontsize=8.5)

    # Rows 1, 2, 3: Predicted Binary Mask, Extracted FG, Error Overlay per model
    for col_idx, tag in enumerate(model_tags):
        m_name = MODEL_DISPLAY_NAMES.get(tag, tag)
        rec = per_img_lookup.get((tag, img_id))
        mask_path = output_root / "masks" / tag / f"{img_id}.png"
        fg_path = output_root / "foregrounds" / tag / f"{img_id}.png"

        if mask_path.exists():
            pm_raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            pm = (pm_raw > 0) if pm_raw is not None else np.zeros((h, w), dtype=bool)
        else:
            pm = np.zeros((h, w), dtype=bool)

        if fg_path.exists():
            fg_bgr = cv2.imread(str(fg_path), cv2.IMREAD_COLOR)
            fg_vis = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2RGB)
        else:
            fg_vis = np.zeros_like(img_rgb)

        err_vis = make_error_overlay(img_rgb, pm, gt_fg, valid)

        iou_val = float(rec["iou"]) if rec is not None else 0.0
        biou_val = float(rec["boundary_iou"]) if rec is not None else 0.0
        fgl_val = float(rec["fg_loss"]) * 100.0 if rec is not None else 100.0
        bgl_val = float(rec["bg_leakage"]) * 100.0 if rec is not None else 0.0
        err_flag = " [ERR]" if (rec is not None and int(rec["had_error"]) == 1) else ""

        axes[1, col_idx].imshow(pm.astype(np.uint8) * 255, cmap="gray", vmin=0, vmax=255)
        axes[1, col_idx].set_title(f"{m_name}{err_flag}\nIoU={iou_val:.3f}, B-IoU={biou_val:.3f}", fontsize=8.5, fontweight="bold")

        axes[2, col_idx].imshow(fg_vis)
        axes[2, col_idx].set_title(f"{m_name}\nExtracted FG", fontsize=8)

        axes[3, col_idx].imshow(err_vis)
        axes[3, col_idx].set_title(f"Error Overlay\nFGLoss={fgl_val:.1f}% | BGLeak={bgl_val:.2f}%", fontsize=7.6)

    active_diffs = [lbl for col, lbl in DIFFICULT_COLUMNS if int(mrow.get(col, 0)) == 1]
    diff_str = ", ".join(active_diffs[:4]) if active_diffs else "Standard"
    fig.suptitle(
        f"[{category_tag}] {img_id} | {mrow['class_name']} ({mrow['wnid']}) | FG={mrow['fg_ratio']*100:.1f}% | {diff_str}",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_summary_charts(
    comp_df: pd.DataFrame,
    diff_df: pd.DataFrame,
    vis_dir: Path,
) -> None:
    """Create summary bar charts, difficult-case heatmap, and speed-accuracy scatter."""
    # 1. Main Metrics Bar Chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=160)
    models = comp_df["model"].tolist()
    y = np.arange(len(models))

    axes[0].barh(y, comp_df["miou_mean"], xerr=1.96 * comp_df["miou_std"] / np.sqrt(comp_df["n_images"]), capsize=3, color="#2b6cb0")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(models, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean IoU (higher is better)")
    axes[0].set_title("Mean IoU with 95% CI")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(y, comp_df["boundary_iou_mean"], color="#2f855a")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Boundary IoU (higher is better)")
    axes[1].set_title("Boundary IoU (d=0.02*diag)")
    axes[1].grid(axis="x", alpha=0.3)

    axes[2].barh(y, comp_df["fg_loss_mean"] * 100.0, label="FG Loss (%)", color="#c53030", alpha=0.85)
    axes[2].barh(y, comp_df["bg_leakage_mean"] * 100.0, left=comp_df["fg_loss_mean"] * 100.0, label="BG Leakage (%)", color="#3182ce", alpha=0.85)
    axes[2].set_yticks(y)
    axes[2].set_yticklabels([])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Error Rate (%) (lower is better)")
    axes[2].set_title("FG Loss & BG Leakage")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(vis_dir / "summary_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Difficult-Case mIoU Heatmap
    piv = diff_df.pivot(index="condition_label", columns="model", values="miou_mean")
    ordered_cols = [m for m in comp_df["model"].tolist() if m in piv.columns]
    piv = piv[ordered_cols]
    fig, ax = plt.subplots(figsize=(max(10, 1.3 * len(ordered_cols)), 7.2), dpi=160)
    im = ax.imshow(piv.to_numpy(), cmap="YlGnBu", vmin=max(0.2, float(np.nanmin(piv.to_numpy())) - 0.05), vmax=min(1.0, float(np.nanmax(piv.to_numpy())) + 0.02))
    ax.set_xticks(np.arange(len(ordered_cols)))
    ax.set_xticklabels(ordered_cols, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=8.5)
    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            val = piv.iloc[r, c]
            txt = f"{val:.3f}" if not np.isnan(val) else "N/A"
            color = "white" if (not np.isnan(val) and val > 0.72) else "black"
            ax.text(c, r, txt, ha="center", va="center", color=color, fontsize=7.5)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.03, label="Mean IoU")
    ax.set_title("Segmentation Accuracy (mIoU) Across 11 Challenging ImageNet Subsets", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(vis_dir / "summary_difficult_cases_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Accuracy vs Latency Scatter
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=160)
    for _, row in comp_df.iterrows():
        ax.scatter(row["mean_time_ms"], row["miou_mean"], s=90, zorder=3)
        ax.annotate(
            row["model"],
            (row["mean_time_ms"], row["miou_mean"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax.set_xlabel("Mean Inference Time per Image (ms, log scale)")
    ax.set_ylabel("Mean IoU")
    ax.set_xscale("log")
    ax.set_title("Accuracy vs. Per-Image Inference Latency", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    fig.savefig(vis_dir / "summary_accuracy_vs_latency.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("EVALUATION_MANIFEST.csv"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--vis-dir", type=Path, default=Path("VISUAL_COMPARISONS"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.vis_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_csv(args.manifest)
    per_img_df = pd.read_csv("PER_IMAGE_RESULTS.csv")
    comp_df = pd.read_csv("MODEL_COMPARISON.csv")
    diff_df = pd.read_csv(args.output_root / "analysis" / "DIFFICULT_CASE_COMPARISON.csv")

    model_tags = comp_df["model_tag"].tolist()
    per_img_lookup = {
        (str(r["model_tag"]), str(r["image_id"])): r for _, r in per_img_df.iterrows()
    }
    m_by_id = {str(r["image_id"]): r for _, r in manifest_df.iterrows()}

    # 1. Summary quantitative charts
    generate_summary_charts(comp_df, diff_df, args.vis_dir)

    # 2. Random examples (unbiased random draw from manifest)
    rng = np.random.default_rng(args.seed)
    all_ids = manifest_df["image_id"].astype(str).tolist()
    rand_ids = rng.choice(all_ids, size=min(6, len(all_ids)), replace=False).tolist()
    chosen_ids = set(rand_ids)

    for i, img_id in enumerate(rand_ids, 1):
        out_p = args.vis_dir / f"random_{i:02d}_{img_id}.png"
        render_example_panel(m_by_id[img_id], model_tags, per_img_lookup, args.output_root, out_p, f"Random #{i}")

    # 3. Representative difficult examples (1 per difficult condition, deterministic random from non-chosen)
    for col, desc in DIFFICULT_COLUMNS:
        pool = manifest_df[(manifest_df[col] == 1) & (~manifest_df["image_id"].isin(chosen_ids))]["image_id"].astype(str).tolist()
        if not pool:
            pool = manifest_df[manifest_df[col] == 1]["image_id"].astype(str).tolist()
        if pool:
            pick = str(rng.choice(pool))
            chosen_ids.add(pick)
            short_name = col.replace("diff_", "")
            out_p = args.vis_dir / f"difficult_{short_name}_{pick}.png"
            render_example_panel(m_by_id[pick], model_tags, per_img_lookup, args.output_root, out_p, f"Difficult: {short_name}")

    # 4. Failure cases (worst IoU cases on the best SAM model + largest divergence between models)
    best_tag = str(comp_df.sort_values("miou_mean", ascending=False).iloc[0]["model_tag"])
    best_df = per_img_df[per_img_df["model_tag"] == best_tag].sort_values("iou", ascending=True)
    fail_picks = []
    for _, r in best_df.iterrows():
        iid = str(r["image_id"])
        if iid not in chosen_ids:
            fail_picks.append(iid)
            chosen_ids.add(iid)
        if len(fail_picks) >= 6:
            break

    for i, img_id in enumerate(fail_picks, 1):
        out_p = args.vis_dir / f"failure_{i:02d}_{best_tag}_{img_id}.png"
        render_example_panel(
            m_by_id[img_id], model_tags, per_img_lookup, args.output_root, out_p, f"Failure Case #{i} (lowest {best_tag} IoU)"
        )

    print(f"Generated visual comparisons in {args.vis_dir}")


if __name__ == "__main__":
    main()
