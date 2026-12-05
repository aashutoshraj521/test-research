"""Generate side-by-side instance-level visual comparisons and summary diagnostics in INSTANCE_VISUAL_COMPARISONS/."""

import json
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent

INSTANCE_PALETTE = [
    (255, 65, 54),   # red
    (0, 180, 255),   # cyan-blue
    (46, 204, 64),   # green
    (255, 195, 0),   # gold
    (200, 80, 255),  # violet
    (255, 133, 27),  # orange
]


def draw_multi_instance_overlay(img_rgb: np.ndarray, masks: List[np.ndarray], boxes: List[List[int]]) -> np.ndarray:
    vis = img_rgb.copy().astype(np.float32)
    for k, m in enumerate(masks):
        col = np.array(INSTANCE_PALETTE[k % len(INSTANCE_PALETTE)], dtype=np.float32)
        mb = m.astype(bool)
        if mb.any():
            vis[mb] = 0.52 * vis[mb] + 0.48 * col
    out = vis.astype(np.uint8)
    for k, (m, (x1, y1, x2, y2)) in enumerate(zip(masks, boxes)):
        col_i = INSTANCE_PALETTE[k % len(INSTANCE_PALETTE)]
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, col_i, 2)
        cv2.rectangle(out, (x1, y1), (x2, y2), col_i, 2)
        cv2.putText(out, f"B{k}", (x1 + 3, max(14, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col_i, 2)
    return out


def render_image_instance_panel(
    img_id: str,
    title_prefix: str,
    out_path: Path,
    cohort_row: pd.Series,
    pir_df: pd.DataFrame,
    t1_ver: pd.DataFrame,
    run_hq: pd.DataFrame,
    run_s3: pd.DataFrame,
) -> None:
    with Image.open(cohort_row["image_path"]) as ip:
        img_rgb = np.array(ip.convert("RGB"))
    with Image.open(cohort_row["mask_path"]) as mp:
        mrgb = np.array(mp.convert("RGB"))
    seg_ids = mrgb[:, :, 1].astype(np.int32) * 256 + mrgb[:, :, 0].astype(np.int32)
    gt_sem = (seg_ids == int(cohort_row["class_id"]))
    other_fg = (seg_ids > 0) & (seg_ids != int(cohort_row["class_id"])) & (seg_ids != 1000)

    boxes = json.loads(cohort_row["boxes_xyxy_json"])
    k_boxes = min(len(boxes), 4)
    boxes_show = boxes[:k_boxes]
    iids = [f"{img_id}__box_{i:02d}" for i in range(k_boxes)]

    # Semantic GT panel
    sem_vis = np.zeros_like(img_rgb)
    sem_vis[gt_sem] = (240, 240, 240)
    sem_vis[other_fg] = (245, 145, 50)

    # All-boxes prompt image
    box_vis = img_rgb.copy()
    for k, (x1, y1, x2, y2) in enumerate(boxes):
        col = INSTANCE_PALETTE[k % len(INSTANCE_PALETTE)]
        cv2.rectangle(box_vis, (x1, y1), (x2, y2), col, 2)
        cv2.putText(box_vis, f"B{k}", (x1 + 3, max(14, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

    hq_masks = [cv2.imread(str(run_hq.loc[iid, "mask_saved_path"]), cv2.IMREAD_GRAYSCALE) > 0 for iid in iids]
    s3_masks = [cv2.imread(str(run_s3.loc[iid, "mask_saved_path"]), cv2.IMREAD_GRAYSCALE) > 0 for iid in iids]

    hq_ov = draw_multi_instance_overlay(img_rgb, hq_masks, boxes_show)
    s3_ov = draw_multi_instance_overlay(img_rgb, s3_masks, boxes_show)

    # Check if Tier-1 verified masks exist for any boxes in this image
    t1_masks = []
    has_any_t1 = False
    for iid in iids:
        if iid in t1_ver.index:
            has_any_t1 = True
            t1_masks.append(cv2.imread(str(t1_ver.loc[iid, "gt_mask_path"]), cv2.IMREAD_GRAYSCALE) > 0)
        else:
            t1_masks.append(np.zeros(img_rgb.shape[:2], dtype=bool))
    t1_ov = draw_multi_instance_overlay(img_rgb, t1_masks, boxes_show) if has_any_t1 else sem_vis

    n_rows = 1 + k_boxes
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 3.5 * n_rows), dpi=115)
    axes[0, 0].imshow(box_vis)
    axes[0, 0].set_title(f"1. Image + {len(boxes)} Target Box(es)", fontsize=10, fontweight="bold")
    axes[0, 1].imshow(t1_ov if has_any_t1 else sem_vis)
    axes[0, 1].set_title("2. Verified Instance GT" if has_any_t1 else "2. Semantic GT (White=Tgt, Orange=Other)", fontsize=10, fontweight="bold")
    axes[0, 2].imshow(hq_ov)
    axes[0, 2].set_title("3. HQ-SAM 2 Independent Overlay", fontsize=10, fontweight="bold")
    axes[0, 3].imshow(s3_ov)
    axes[0, 3].set_title("4. SAM 3.1 (PVS) Independent Overlay", fontsize=10, fontweight="bold")
    for c in range(4):
        axes[0, c].axis("off")

    hq_sub = pir_df[(pir_df["model_tag"] == "hq_sam2") & (pir_df["image_id"] == img_id)].set_index("instance_id")
    s3_sub = pir_df[(pir_df["model_tag"] == "sam3_1_pvs") & (pir_df["image_id"] == img_id)].set_index("instance_id")

    for r_i, iid in enumerate(iids):
        rr = r_i + 1
        rh = hq_sub.loc[iid]
        rs = s3_sub.loc[iid]
        hq_fg = cv2.cvtColor(cv2.imread(str(run_hq.loc[iid, "fg_saved_path"])), cv2.COLOR_BGR2RGB)
        s3_fg = cv2.cvtColor(cv2.imread(str(run_s3.loc[iid, "fg_saved_path"])), cv2.COLOR_BGR2RGB)

        # Binary masks
        axes[rr, 0].imshow(hq_masks[r_i], cmap="gray")
        axes[rr, 1].imshow(hq_fg)
        axes[rr, 2].imshow(s3_masks[r_i], cmap="gray")
        axes[rr, 3].imshow(s3_fg)

        if int(rh["is_tier1_verified"]) == 1:
            lbl_h = f"T1-IoU={rh['t1_iou']:.3f}, B-IoU={rh['t1_boundary_iou']:.3f}"
            lbl_s = f"T1-IoU={rs['t1_iou']:.3f}, B-IoU={rs['t1_boundary_iou']:.3f}"
        else:
            lbl_h = f"T2-IoU={rh['t2_box_iou']:.3f}, Spill={rh['spill_outside_own_box_ratio']*100:.1f}%"
            lbl_s = f"T2-IoU={rs['t2_box_iou']:.3f}, Spill={rs['spill_outside_own_box_ratio']*100:.1f}%"

        axes[rr, 0].set_title(f"HQ-SAM 2 Box {r_i} Mask | {lbl_h}", fontsize=9)
        axes[rr, 1].set_title(f"HQ-SAM 2 FG | PeerIoU={rh['max_peer_mask_iou']:.2f}, Conf={rh['pred_conf_api']:.2f}", fontsize=9)
        axes[rr, 2].set_title(f"SAM 3.1 PVS Box {r_i} Mask | {lbl_s}", fontsize=9)
        axes[rr, 3].set_title(f"SAM 3.1 FG | PeerIoU={rs['max_peer_mask_iou']:.2f}, IoUsig={rs['pred_iou_calibrated']:.2f}", fontsize=9)
        for c in range(4):
            axes[rr, c].axis("off")

    fig.suptitle(
        f"[{title_prefix}] {img_id} | {cohort_row['class_name']} ({cohort_row['wnid']}) | Boxes={len(boxes)}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path)
    plt.close(fig)


def generate_summary_charts(vis_dir: Path, pir_df: pd.DataFrame, comp_df: pd.DataFrame, conf_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=130)

    # Panel A: Tier-1 Metrics Bar Chart
    ax = axes[0, 0]
    metrics = ["t1_miou", "t1_dice", "t1_boundary_iou", "t1_boundary_f1", "t1_precision", "t1_recall"]
    labels = ["mIoU", "Dice", "Boundary IoU", "Boundary F1", "Precision", "Recall"]
    hq_vals = [float(comp_df.loc[comp_df["model_tag"] == "hq_sam2", m].iloc[0]) for m in metrics]
    s3_vals = [float(comp_df.loc[comp_df["model_tag"] == "sam3_1_pvs", m].iloc[0]) for m in metrics]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, hq_vals, w, label="HQ-SAM 2", color="#1f77b4")
    b2 = ax.bar(x + w / 2, s3_vals, w, label="SAM 3.1 (PVS)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylim(0.50, 1.02)
    ax.set_title("A. Tier-1 Verified True Instance Accuracy (N=153)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for rect in list(b1) + list(b2):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.008, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)

    # Panel B: Tier-1 Stratum Breakdown & Tier-2 Box-Constrained Comparison
    ax = axes[0, 1]
    strata = ["t1_single_miou", "t1_multi_disjoint_miou", "t1_multi_overlap_miou", "t2_box_iou_valid", "t2_unclipped_iou_valid"]
    slabels = ["T1 Single\n(n=55)", "T1 Multi\nDisjoint (n=53)", "T1 Multi\nOverlap (n=45)", "T2 Valid\nBox-Clipped", "T2 Valid\nUnclipped"]
    hq_s = [float(comp_df.loc[comp_df["model_tag"] == "hq_sam2", m].iloc[0]) for m in strata]
    s3_s = [float(comp_df.loc[comp_df["model_tag"] == "sam3_1_pvs", m].iloc[0]) for m in strata]
    x2 = np.arange(len(slabels))
    b1 = ax.bar(x2 - w / 2, hq_s, w, label="HQ-SAM 2", color="#1f77b4")
    b2 = ax.bar(x2 + w / 2, s3_s, w, label="SAM 3.1 (PVS)", color="#ff7f0e")
    ax.set_xticks(x2)
    ax.set_xticklabels(slabels, fontsize=8.5)
    ax.set_ylim(0.50, 1.02)
    ax.set_title("B. Tier-1 Stratum & Tier-2 Approximate mIoU", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for rect in list(b1) + list(b2):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.008, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)

    # Panel C: Instance Isolation Errors & Duplicate Extraction Rates (%)
    ax = axes[1, 0]
    err_cols = ["multi_duplicate_high_iou07_rate", "multi_duplicate_distinct_box_iou05_rate", "multi_peer_disjoint_captured_rate", "spill_gt15pct_rate", "t1_failure_rate"]
    elabels = ["Peer Mask\nIoU>=0.70", "Distinct Boxes\nMask IoU>=0.50", "Captures Disjoint\nPeer GT (>=25%)", "Outside-Box\nSpill >15%", "Tier-1 Fail\n(IoU<0.50)"]
    hq_e = [100.0 * float(comp_df.loc[comp_df["model_tag"] == "hq_sam2", m].iloc[0]) for m in err_cols]
    s3_e = [100.0 * float(comp_df.loc[comp_df["model_tag"] == "sam3_1_pvs", m].iloc[0]) for m in err_cols]
    x3 = np.arange(len(elabels))
    b1 = ax.bar(x3 - w / 2, hq_e, w, label="HQ-SAM 2", color="#1f77b4")
    b2 = ax.bar(x3 + w / 2, s3_e, w, label="SAM 3.1 (PVS)", color="#ff7f0e")
    ax.set_xticks(x3)
    ax.set_xticklabels(elabels, fontsize=8.5)
    ax.set_ylabel("Rate (%) — Lower is Better")
    ax.set_title("C. Instance Isolation Failures & Duplicate Extraction Rates", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for rect in list(b1) + list(b2):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.3, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)

    # Panel D: Confidence Score vs Verified Tier-1 IoU Scatter
    ax = axes[1, 1]
    t1_hq = pir_df[(pir_df["model_tag"] == "hq_sam2") & (pir_df["is_tier1_verified"] == 1)]
    t1_s3 = pir_df[(pir_df["model_tag"] == "sam3_1_pvs") & (pir_df["is_tier1_verified"] == 1)]
    rho_hq = float(conf_df[(conf_df["model_tag"] == "hq_sam2") & (conf_df["eval_tier"] == "tier1_verified") & (conf_df["score_signal"] == "pred_conf_api")]["spearman_rho"].iloc[0])
    rho_s3 = float(conf_df[(conf_df["model_tag"] == "sam3_1_pvs") & (conf_df["eval_tier"] == "tier1_verified") & (conf_df["score_signal"] == "pred_iou_calibrated")]["spearman_rho"].iloc[0])

    ax.scatter(t1_hq["pred_conf_api"], t1_hq["t1_iou"], alpha=0.65, s=26, color="#1f77b4", label=f"HQ-SAM 2 IoU Score (rho={rho_hq:.3f})")
    ax.scatter(t1_s3["pred_iou_calibrated"], t1_s3["t1_iou"], alpha=0.65, s=26, marker="^", color="#ff7f0e", label=f"SAM 3.1 Hooked IoU_sig (rho={rho_s3:.3f}; API out_probs=1.0)")
    ax.axhline(0.50, color="red", linestyle="--", linewidth=1, alpha=0.6, label="Failure Threshold (IoU=0.50)")
    ax.set_xlabel("Predicted Confidence / Calibrated IoU Score")
    ax.set_ylabel("True Tier-1 Instance IoU")
    ax.set_xlim(0.45, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.set_title("D. Predicted Confidence vs. True Instance Quality", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(vis_dir / "summary_instance_comparison.png")
    plt.close(fig)


def main():
    base_dir = ROOT_DIR / "outputs" / "instance_eval"
    vis_dir = ROOT_DIR / "INSTANCE_VISUAL_COMPARISONS"
    vis_dir.mkdir(parents=True, exist_ok=True)

    cohort_df = pd.read_csv(base_dir / "IMAGE_COHORT.csv").set_index("image_id")
    pir_df = pd.read_csv(ROOT_DIR / "PER_INSTANCE_RESULTS.csv")
    comp_df = pd.read_csv(ROOT_DIR / "INSTANCE_MODEL_COMPARISON.csv")
    conf_df = pd.read_csv(base_dir / "CONFIDENCE_CORRELATION.csv")
    t1_ver = pd.read_csv(base_dir / "TIER1_VERIFIED.csv").set_index("instance_id")
    run_hq = pd.read_csv(base_dir / "hq_sam2_instance_run.csv").set_index("instance_id")
    run_s3 = pd.read_csv(base_dir / "sam3_1_pvs_instance_run.csv").set_index("instance_id")
    pairs_df = pd.read_csv(base_dir / "DUPLICATE_EXTRACTION_PAIRS.csv")

    generate_summary_charts(vis_dir, pir_df, comp_df, conf_df)

    # 1) Verified overlapping multi-target instances (successes & contrasts)
    overlap_imgs = [
        ("verified_overlap_goldfish", "ILSVRC2012_val_00028713"),
        ("verified_overlap_boston_bull", "ILSVRC2012_val_00010290"),
        ("verified_overlap_french_horn", "ILSVRC2012_val_00007536"),
        ("verified_overlap_marmoset", "ILSVRC2012_val_00039866"),
    ]
    for prefix, img_id in overlap_imgs:
        if img_id in cohort_df.index:
            render_image_instance_panel(img_id, prefix, vis_dir / f"{prefix}_{img_id}.png", cohort_df.loc[img_id], pir_df, t1_ver, run_hq, run_s3)

    # 2) Verified disjoint multi-target instances
    disjoint_imgs = [
        ("verified_disjoint_cocker", "ILSVRC2012_val_00034933"),
        ("verified_disjoint_warthog", "ILSVRC2012_val_00043023"),
        ("verified_disjoint_gas_pump", "ILSVRC2012_val_00040715"),
    ]
    for prefix, img_id in disjoint_imgs:
        if img_id in cohort_df.index:
            render_image_instance_panel(img_id, prefix, vis_dir / f"{prefix}_{img_id}.png", cohort_df.loc[img_id], pir_df, t1_ver, run_hq, run_s3)

    # 3) Top Duplicate-Extraction Failures across separate boxes (box_iou < 0.30, max mask IoU >= 0.50)
    distinct_dups = pairs_df[(pairs_df["box_iou"] < 0.30) & ((pairs_df["hq_sam2_mask_iou"] >= 0.50) | (pairs_df["sam3_1_pvs_mask_iou"] >= 0.50))].copy()
    if len(distinct_dups) > 0:
        distinct_dups["max_m_iou"] = distinct_dups[["hq_sam2_mask_iou", "sam3_1_pvs_mask_iou"]].max(axis=1)
        distinct_dups = distinct_dups.sort_values("max_m_iou", ascending=False)
        seen_d = set()
        d_i = 0
        for _, pr in distinct_dups.iterrows():
            im_id = pr["image_id"]
            if im_id in seen_d:
                continue
            seen_d.add(im_id)
            d_i += 1
            render_image_instance_panel(im_id, f"duplicate_collapse_{d_i:02d}", vis_dir / f"duplicate_collapse_{d_i:02d}_{im_id}.png", cohort_df.loc[im_id], pir_df, t1_ver, run_hq, run_s3)
            if d_i >= 4:
                break

    # 4) Worst Tier-1 Verified Genuine Failures (HQ-SAM 2 vs SAM 3.1 PVS)
    hq_t1_fails = pir_df[(pir_df["model_tag"] == "hq_sam2") & (pir_df["is_tier1_verified"] == 1) & (pir_df["t1_failure"] == 1)].sort_values("t1_iou")
    seen_f = set()
    f_i = 0
    for _, fr in hq_t1_fails.iterrows():
        im_id = fr["image_id"]
        if im_id in seen_f:
            continue
        seen_f.add(im_id)
        f_i += 1
        render_image_instance_panel(im_id, f"tier1_failure_{f_i:02d}", vis_dir / f"tier1_failure_{f_i:02d}_{im_id}.png", cohort_df.loc[im_id], pir_df, t1_ver, run_hq, run_s3)
        if f_i >= 4:
            break

    # Also add SAM 3.1 PVS unique Tier-1 failures where HQ-SAM 2 succeeded (if any)
    t1_p = pir_df[pir_df["is_tier1_verified"] == 1].pivot(index="instance_id", columns="model_tag", values="t1_iou")
    if "hq_sam2" in t1_p.columns and "sam3_1_pvs" in t1_p.columns:
        t1_p["gap_hq_minus_s3"] = t1_p["hq_sam2"] - t1_p["sam3_1_pvs"]
        s3_worst = t1_p.sort_values("gap_hq_minus_s3", ascending=False)
        for iid, _ in s3_worst.head(4).iterrows():
            im_id = iid.split("__box_")[0]
            if im_id not in seen_f:
                seen_f.add(im_id)
                render_image_instance_panel(im_id, f"contrast_hq_wins_{im_id}", vis_dir / f"contrast_hq_wins_{im_id}.png", cohort_df.loc[im_id], pir_df, t1_ver, run_hq, run_s3)
                break
        hq_worst = t1_p.sort_values("gap_hq_minus_s3", ascending=True)
        for iid, _ in hq_worst.head(4).iterrows():
            im_id = iid.split("__box_")[0]
            if im_id not in seen_f:
                seen_f.add(im_id)
                render_image_instance_panel(im_id, f"contrast_sam31_wins_{im_id}", vis_dir / f"contrast_sam31_wins_{im_id}.png", cohort_df.loc[im_id], pir_df, t1_ver, run_hq, run_s3)
                break

    # 5) Annotation Mismatch examples
    mm_examples = ["ILSVRC2012_val_00029533", "ILSVRC2012_val_00045886", "ILSVRC2012_val_00011705"]
    for idx_m, im_id in enumerate(mm_examples, start=1):
        if im_id in cohort_df.index:
            render_image_instance_panel(im_id, f"annotation_mismatch_{idx_m:02d}", vis_dir / f"annotation_mismatch_{idx_m:02d}_{im_id}.png", cohort_df.loc[im_id], pir_df, t1_ver, run_hq, run_s3)

    saved = sorted(vis_dir.glob("*.png"))
    print(f"Generated {len(saved)} visual comparison panels in {vis_dir}")


if __name__ == "__main__":
    main()
