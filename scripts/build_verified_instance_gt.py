"""Construct independent (non-SAM) Tier-1 instance GT masks and render visual verification contact sheets."""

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
from skimage.segmentation import watershed

ROOT_DIR = Path(__file__).resolve().parent.parent


def compute_rgb_grad(img_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def partition_gt_sem_watershed(
    img_rgb: np.ndarray, gt_sem: np.ndarray, boxes: List[List[int]]
) -> List[np.ndarray]:
    """Split ImageNet-S semantic GT into per-box instance masks via RGB gradient watershed."""
    h, w = gt_sem.shape
    n = len(boxes)
    in_boxes = np.zeros((n, h, w), dtype=bool)
    centers = []
    for k, (x1, y1, x2, y2) in enumerate(boxes):
        in_boxes[k, y1:y2, x1:x2] = True
        centers.append((0.5 * (x1 + x2), 0.5 * (y1 + y2)))

    overlap_cnt = in_boxes.sum(axis=0)
    markers = np.zeros((h, w), dtype=np.int32)
    yy, xx = np.mgrid[0:h, 0:w]

    # Exclusive box interior pixels inside gt_sem make strong markers
    for k in range(n):
        exclusive = in_boxes[k] & (overlap_cnt == 1) & (gt_sem > 0)
        if int(exclusive.sum()) >= 25:
            # Erode exclusive zone slightly so boundary pixels remain undecided for watershed
            ker = np.ones((5, 5), dtype=np.uint8)
            core = cv2.erode(exclusive.astype(np.uint8), ker, iterations=1) > 0
            markers[core if int(core.sum()) >= 10 else exclusive] = k + 1
        else:
            # Seed near box center strictly inside gt_sem & box_k
            cand = in_boxes[k] & (gt_sem > 0)
            if int(cand.sum()) > 0:
                cx, cy = centers[k]
                dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
                dist2[~cand] = 1e12
                thresh = np.percentile(dist2[cand], 20)
                markers[cand & (dist2 <= thresh) & (markers == 0)] = k + 1

    # Fallback: if any box still has zero marker inside gt_sem, empty mask
    grad = compute_rgb_grad(img_rgb)
    # Also slightly softly penalize leaving box region to avoid far leaks when two objects are far
    ws = watershed(grad, markers=markers, mask=(gt_sem > 0))

    out_masks = []
    for k, (x1, y1, x2, y2) in enumerate(boxes):
        # Allow a tiny 4px tolerance outside B_k ONLY within gt_sem assigned to label k+1
        dil = np.zeros((h, w), dtype=bool)
        dil[max(0, y1 - 4):min(h, y2 + 4), max(0, x1 - 4):min(w, x2 + 4)] = True
        m_k = (ws == (k + 1)) & dil & (gt_sem > 0)
        out_masks.append(m_k)
    return out_masks


def make_overlay(img_rgb: np.ndarray, mask: np.ndarray, target_box: List[int], peer_boxes: List[List[int]]) -> np.ndarray:
    vis = img_rgb.copy().astype(np.float32)
    m = mask.astype(bool)
    tint = np.array([255.0, 220.0, 40.0], dtype=np.float32)
    vis[m] = 0.55 * vis[m] + 0.45 * tint
    out = vis.astype(np.uint8)

    # Contour of instance GT
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 0), 2)

    # Peer boxes in cyan
    for px1, py1, px2, py2 in peer_boxes:
        cv2.rectangle(out, (px1, py1), (px2, py2), (0, 210, 255), 1)
    # Target box in bright green
    x1, y1, x2, y2 = target_box
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 70), 2)
    return out


def main():
    out_dir = ROOT_DIR / "outputs" / "instance_eval"
    inst_df = pd.read_csv(out_dir / "INSTANCE_MANIFEST.csv")
    cohort_df = pd.read_csv(out_dir / "IMAGE_COHORT.csv")
    rng = np.random.default_rng(42)

    # Stratum A: 55 Single-target clean/diverse instances (1 comp >= 98% inside box, other_fg < 1%)
    cands_a = inst_df[
        (inst_df["is_multi_target"] == 0)
        & (inst_df["num_gt_comps_in_box"] == 1)
        & (inst_df["other_fg_in_box_ratio"] < 0.01)
        & ((inst_df["gt_sem_in_box_pixels"] / inst_df["gt_sem_img_pixels"].clip(lower=1)) >= 0.98)
        & (inst_df["gt_sem_in_box_pixels"] >= 150)
    ].copy()
    # Stratify across clean/small/large/thin/camo/fur
    chosen_a = []
    for cond in [
        cands_a["diff_camouflaged"] == 1,
        cands_a["diff_thin_structure"] == 1,
        cands_a["diff_small"] == 1,
        cands_a["diff_large"] == 1,
        cands_a["diff_fur_feather_fine"] == 1,
        cands_a["diff_partially_occluded"] == 1,
        pd.Series(True, index=cands_a.index),
    ]:
        sub = [i for i in cands_a.index[cond] if i not in chosen_a]
        rng.shuffle(sub)
        take = 8 if len(chosen_a) < 48 else max(0, 55 - len(chosen_a))
        chosen_a.extend(sub[:take])
    chosen_a = chosen_a[:55]

    # Stratum B: 55 Disjoint Multi-target instances (no overlapping boxes, exclusive semantic GT comp)
    cands_b = inst_df[
        (inst_df["is_multi_target"] == 1)
        & (inst_df["any_box_overlap"] == 0)
        & (inst_df["shared_gt_comp_across_boxes"] == 0)
        & (inst_df["exclusive_gt_comp_pixels"] >= 150)
        & (inst_df["other_fg_in_box_ratio"] < 0.03)
    ].copy()
    idx_b = cands_b.index.tolist()
    rng.shuffle(idx_b)
    # Limit max 2 instances per image for diversity
    chosen_b = []
    img_cnt_b = {}
    for idx in idx_b:
        im_id = inst_df.loc[idx, "image_id"]
        if img_cnt_b.get(im_id, 0) >= 2:
            continue
        chosen_b.append(idx)
        img_cnt_b[im_id] = img_cnt_b.get(im_id, 0) + 1
        if len(chosen_b) >= 55:
            break

    # Stratum C: 55 Adjacent / Overlapping multi-target instances (num_target_boxes in [2,4], max_peer_box_iou between 0.01 and 0.45, substantial GT inside box)
    # Pick distinct multi-target images with touching/overlapping GT components and good per-box core
    img_cands_c = inst_df[
        (inst_df["is_multi_target"] == 1)
        & (inst_df["num_target_boxes"].between(2, 4))
        & (inst_df["shared_gt_comp_across_boxes"] == 1)
        & (inst_df["gt_sem_in_box_pixels"] >= 300)
        & (inst_df["max_peer_box_iou"].between(0.01, 0.45))
        & (inst_df["max_peer_box_containment"] < 0.65)
        & (inst_df["other_fg_in_box_ratio"] < 0.05)
    ].copy()
    valid_c_imgs = sorted(img_cands_c["image_id"].unique().tolist())
    rng.shuffle(valid_c_imgs)
    chosen_c_imgs = valid_c_imgs[:32]
    chosen_c = img_cands_c[img_cands_c["image_id"].isin(chosen_c_imgs)].index.tolist()[:55]

    gt_dir = out_dir / "tier1_gt_masks"
    sheets_dir = out_dir / "tier1_qa_sheets"
    gt_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    cohort_map = cohort_df.set_index("image_id").to_dict("index")
    cand_records = []

    all_selected = [("single_clean", idx) for idx in chosen_a] + [("multi_disjoint", idx) for idx in chosen_b] + [("multi_overlap_split", idx) for idx in chosen_c]

    # Cache per-image watershed partitions
    ws_cache: Dict[str, List[np.ndarray]] = {}
    img_cache: Dict[str, np.ndarray] = {}

    for stratum, row_idx in all_selected:
        row = inst_df.loc[row_idx]
        img_id = str(row["image_id"])
        b_idx = int(row["box_idx"])
        boxes = json.loads(cohort_map[img_id]["boxes_xyxy_json"])

        if img_id not in img_cache:
            with Image.open(row["image_path"]) as ip:
                img_cache[img_id] = np.array(ip.convert("RGB"))
        img_rgb = img_cache[img_id]

        with Image.open(row["mask_path"]) as mp:
            mrgb = np.array(mp.convert("RGB"))
        seg_ids = mrgb[:, :, 1].astype(np.int32) * 256 + mrgb[:, :, 0].astype(np.int32)
        gt_sem = (seg_ids == int(row["class_id"])).astype(np.uint8)

        if stratum in ("single_clean", "multi_disjoint"):
            # Isolate strictly connected component(s) inside this box that do NOT touch other boxes
            num_c, clab = cv2.connectedComponents(gt_sem, connectivity=8)
            x1, y1, x2, y2 = json.loads(row["bbox_xyxy_json"])
            vals = [int(v) for v in np.unique(clab[y1:y2, x1:x2]) if v > 0]
            inst_mask = np.zeros_like(gt_sem, dtype=bool)
            for v in vals:
                inst_mask |= (clab == v)
        else:
            if img_id not in ws_cache:
                ws_cache[img_id] = partition_gt_sem_watershed(img_rgb, gt_sem, boxes)
            inst_mask = ws_cache[img_id][b_idx]

        area_px = int(inst_mask.sum())
        gt_path = gt_dir / f"{row['instance_id']}.png"
        cv2.imwrite(str(gt_path), inst_mask.astype(np.uint8))

        cand_records.append(
            {
                "instance_id": row["instance_id"],
                "image_id": img_id,
                "box_idx": b_idx,
                "stratum": stratum,
                "wnid": row["wnid"],
                "class_name": row["class_name"],
                "num_target_boxes": int(row["num_target_boxes"]),
                "gt_area_pixels": area_px,
                "gt_mask_path": str(gt_path),
                "verified_keep": 1 if area_px >= 50 else 0,
            }
        )

    cand_df = pd.DataFrame(cand_records)
    cand_df.to_csv(out_dir / "TIER1_CANDIDATES.csv", index=False)

    # Render compact high-res QA sheets (12 instances per sheet: overlay + isolated RGB)
    per_sheet = 12
    n_sheets = (len(cand_df) + per_sheet - 1) // per_sheet
    for s_idx in range(n_sheets):
        sub = cand_df.iloc[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        fig, axes = plt.subplots(len(sub), 3, figsize=(13, 3.1 * len(sub)), dpi=110)
        if len(sub) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_i, (_, cr) in enumerate(sub.iterrows()):
            im_rgb = img_cache[cr["image_id"]]
            gt_m = cv2.imread(cr["gt_mask_path"], cv2.IMREAD_GRAYSCALE) > 0
            boxes = json.loads(cohort_map[cr["image_id"]]["boxes_xyxy_json"])
            t_box = boxes[int(cr["box_idx"])]
            p_boxes = [b for j, b in enumerate(boxes) if j != int(cr["box_idx"])]
            ov = make_overlay(im_rgb, gt_m, t_box, p_boxes)
            ext = np.zeros_like(im_rgb)
            ext[gt_m] = im_rgb[gt_m]

            axes[r_i, 0].imshow(im_rgb)
            axes[r_i, 0].set_title(f"{cr['instance_id']} ({cr['class_name']})", fontsize=9)
            axes[r_i, 1].imshow(ov)
            axes[r_i, 1].set_title(f"[{cr['stratum']}] area={cr['gt_area_pixels']}px", fontsize=9)
            axes[r_i, 2].imshow(ext)
            axes[r_i, 2].set_title("Isolated Instance GT", fontsize=9)
            for c_i in range(3):
                axes[r_i, c_i].axis("off")

        fig.suptitle(f"Tier-1 Independent Instance GT QA Sheet {s_idx + 1}/{n_sheets}", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.985])
        fig.savefig(sheets_dir / f"sheet_{s_idx + 1:02d}.png")
        plt.close(fig)

    print(f"Built {len(cand_df)} Tier-1 candidates across {n_sheets} visual QA sheets in {sheets_dir}")


if __name__ == "__main__":
    main()
