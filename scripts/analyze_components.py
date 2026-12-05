"""Experiment B: 1-pixel 8-connected component extraction, metadata, largest-component audit, and QA sheet generation."""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from common_metrics import decode_imagenets_mask


def render_component_qa_sheets(
    cand_df: pd.DataFrame,
    inst_map: Dict[str, pd.Series],
    cohort_boxes_map: Dict[str, List[List[int]]],
    run_hq_map: Dict[str, str],
    out_dir: Path,
    per_sheet: int = 10,
) -> int:
    """Render high-res Component QA contact sheets (without any model similarity score) for visual labeling."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_sheets = (len(cand_df) + per_sheet - 1) // per_sheet
    img_cache: Dict[str, np.ndarray] = {}
    lbl_cache: Dict[str, Tuple[np.ndarray, int]] = {}

    for s_idx in range(n_sheets):
        sub = cand_df.iloc[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        fig, axes = plt.subplots(len(sub), 4, figsize=(16, 2.9 * len(sub)), dpi=115)
        if len(sub) == 1:
            axes = np.expand_dims(axes, axis=0)

        for r_i, (_, row) in enumerate(sub.iterrows()):
            iid = str(row["instance_id"])
            img_id = str(row["image_id"])
            irow = inst_map[iid]
            if img_id not in img_cache:
                bgr = cv2.imread(str(irow["image_path"]), cv2.IMREAD_COLOR)
                img_cache[img_id] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img_rgb = img_cache[img_id]
            h, w = img_rgb.shape[:2]

            if iid not in lbl_cache:
                m_u8 = cv2.imread(run_hq_map[iid], cv2.IMREAD_UNCHANGED)
                _, labels = cv2.connectedComponents((m_u8 > 0).astype(np.uint8), connectivity=8)
                lbl_cache[iid] = labels
            labels = lbl_cache[iid]

            ref_lbl = int(row["ref_cv_label"])
            cand_lbl = int(row["cand_cv_label"])
            ref_mask = labels == ref_lbl
            cand_mask = labels == cand_lbl

            # Panel 0: Full image + target box (green) + peer boxes (cyan) + C1 (blue tint) + Ck (red/yellow contour)
            ov = img_rgb.copy().astype(np.float32)
            ov[ref_mask] = 0.55 * ov[ref_mask] + 0.45 * np.array([40.0, 140.0, 255.0], dtype=np.float32)
            ov[cand_mask] = 0.30 * ov[cand_mask] + 0.70 * np.array([255.0, 40.0, 60.0], dtype=np.float32)
            ov_u8 = ov.astype(np.uint8)
            all_boxes = cohort_boxes_map[img_id]
            b_idx = int(row["box_idx"])
            for j, pb in enumerate(all_boxes):
                if j != b_idx:
                    cv2.rectangle(ov_u8, (pb[0], pb[1]), (pb[2], pb[3]), (0, 210, 255), 1)
            tx1, ty1, tx2, ty2 = all_boxes[b_idx]
            cv2.rectangle(ov_u8, (tx1, ty1), (tx2, ty2), (0, 255, 70), 2)
            # Also draw zoomed box around candidate component
            cx1, cy1, cx2, cy2 = json.loads(row["component_bbox_xyxy_json"])
            pad_c = max(12, int(0.4 * max(cx2 - cx1, cy2 - cy1)))
            zx1, zy1 = max(0, cx1 - pad_c), max(0, cy1 - pad_c)
            zx2, zy2 = min(w, cx2 + pad_c), min(h, cy2 + pad_c)
            cv2.rectangle(ov_u8, (zx1, zy1), (zx2, zy2), (255, 225, 0), 2)

            # Panel 1: Tight Reference C1 RGB crop (masked)
            rx1, ry1, rx2, ry2 = json.loads(row["ref_bbox_xyxy_json"])
            ref_crop = np.full((ry2 - ry1, rx2 - rx1, 3), 128, dtype=np.uint8)
            rm_sub = ref_mask[ry1:ry2, rx1:rx2]
            ref_crop[rm_sub] = img_rgb[ry1:ry2, rx1:rx2][rm_sub]

            # Panel 2: Candidate context zoom (unmasked RGB with red contour of Ck)
            ctx_crop = img_rgb[zy1:zy2, zx1:zx2].copy()
            cnts, _ = cv2.findContours(cand_mask[zy1:zy2, zx1:zx2].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ctx_crop, cnts, -1, (255, 40, 60), 2)

            # Panel 3: Tight Candidate Ck RGB crop (masked on gray)
            cand_crop = np.full((cy2 - cy1, cx2 - cx1, 3), 128, dtype=np.uint8)
            cm_sub = cand_mask[cy1:cy2, cx1:cx2]
            cand_crop[cm_sub] = img_rgb[cy1:cy2, cx1:cx2][cm_sub]

            axes[r_i, 0].imshow(ov_u8)
            axes[r_i, 0].set_title(
                f"{row['component_id']} | {row['class_name']}", fontsize=8.5
            )
            axes[r_i, 1].imshow(ref_crop)
            axes[r_i, 1].set_title(
                f"Ref C1 ({row['ref_area_px']}px)", fontsize=8.5
            )
            axes[r_i, 2].imshow(ctx_crop)
            axes[r_i, 2].set_title(
                f"Cand Context | dist={row['distance_from_ref_px']:.1f}px | boxOv={row['overlap_with_target_box_ratio']:.2f}",
                fontsize=8.5,
            )
            axes[r_i, 3].imshow(cand_crop)
            axes[r_i, 3].set_title(
                f"Cand Ck ({row['component_area_px']}px) | peerOv={row['overlap_with_neighbor_box_ratio']:.2f}",
                fontsize=8.5,
            )
            for c in range(4):
                axes[r_i, c].axis("off")

        fig.suptitle(
            f"Component Reference QA Sheet {s_idx + 1}/{n_sheets} (Blue=Ref C1, Red=Cand Ck, Green=TargetBox, Cyan=PeerBoxes)",
            fontsize=11,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.985])
        fig.savefig(out_dir / f"comp_qa_{s_idx + 1:02d}.png")
        plt.close(fig)

    return n_sheets


def render_largest_comp_audit_sheets(
    audit_df: pd.DataFrame,
    inst_map: Dict[str, pd.Series],
    cohort_boxes_map: Dict[str, List[List[int]]],
    run_hq_map: Dict[str, str],
    out_dir: Path,
) -> None:
    """Render visual audit contact sheets for flagged/defective largest-component cases."""
    out_dir.mkdir(parents=True, exist_ok=True)
    flagged = audit_df[
        audit_df["audit_category"].isin(
            ["NEIGHBORING_OBJECT", "INCORRECT_SEGMENTATION_REGION", "COMBINATION_TARGET_AND_UNWANTED"]
        )
        | (audit_df["ref_differs_from_global_largest"] == 1)
    ].copy()
    # Prioritize Tier-1 + worst IoU/precision cases
    flagged = flagged.sort_values(
        ["is_tier1_verified", "ref_differs_from_global_largest", "c1_precision"],
        ascending=[False, False, True],
    ).head(36)

    per_sheet = 9
    n_sheets = max(1, (len(flagged) + per_sheet - 1) // per_sheet)
    for s_idx in range(n_sheets):
        sub = flagged.iloc[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        if len(sub) == 0:
            break
        fig, axes = plt.subplots(len(sub), 3, figsize=(13, 3.0 * len(sub)), dpi=115)
        if len(sub) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_i, (_, row) in enumerate(sub.iterrows()):
            iid = str(row["instance_id"])
            img_id = str(row["image_id"])
            irow = inst_map[iid]
            bgr = cv2.imread(str(irow["image_path"]), cv2.IMREAD_COLOR)
            img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            m_u8 = cv2.imread(run_hq_map[iid], cv2.IMREAD_UNCHANGED)
            _, labels = cv2.connectedComponents((m_u8 > 0).astype(np.uint8), connectivity=8)
            c1 = labels == int(row["ref_cv_label"])
            sec = (m_u8 > 0) & (~c1)

            ov = img_rgb.copy().astype(np.float32)
            ov[c1] = 0.50 * ov[c1] + 0.50 * np.array([255.0, 90.0, 40.0], dtype=np.float32)
            ov[sec] = 0.50 * ov[sec] + 0.50 * np.array([40.0, 200.0, 255.0], dtype=np.float32)
            ov_u8 = ov.astype(np.uint8)
            boxes = cohort_boxes_map[img_id]
            b_idx = int(row["box_idx"])
            for j, pb in enumerate(boxes):
                if j != b_idx:
                    cv2.rectangle(ov_u8, (pb[0], pb[1]), (pb[2], pb[3]), (0, 210, 255), 1)
            tx1, ty1, tx2, ty2 = boxes[b_idx]
            cv2.rectangle(ov_u8, (tx1, ty1), (tx2, ty2), (0, 255, 70), 2)

            c1_rgb = np.zeros_like(img_rgb)
            c1_rgb[c1] = img_rgb[c1]

            axes[r_i, 0].imshow(img_rgb)
            axes[r_i, 0].set_title(f"{iid} | {row['class_name']} (T1={int(row['is_tier1_verified'])})", fontsize=8.5)
            axes[r_i, 1].imshow(ov_u8)
            axes[r_i, 1].set_title(
                f"C1(orange) vs Sec(cyan) | {row['audit_category']}", fontsize=8.5
            )
            axes[r_i, 2].imshow(c1_rgb)
            axes[r_i, 2].set_title(
                f"C1 Prec={row['c1_precision']:.2f}, IoU={row['c1_iou']:.2f}, OthCat={row['c1_other_cat_overlap_ratio']:.2f}",
                fontsize=8.5,
            )
            for c in range(3):
                axes[r_i, c].axis("off")

        fig.suptitle(f"Largest-Component Assumption Audit Sheet {s_idx + 1}/{n_sheets}", fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.985])
        fig.savefig(out_dir / f"lca_audit_{s_idx + 1:02d}.png")
        plt.close(fig)


def main():
    t0 = time.perf_counter()
    base_dir = ROOT_DIR / "outputs" / "instance_eval"
    inst_df = pd.read_csv(base_dir / "INSTANCE_MANIFEST.csv")
    cohort_df = pd.read_csv(base_dir / "IMAGE_COHORT.csv")
    t1_ver = pd.read_csv(base_dir / "TIER1_VERIFIED.csv").set_index("instance_id")
    run_hq = pd.read_csv(base_dir / "hq_sam2_instance_run.csv").set_index("instance_id")
    pir = pd.read_csv(ROOT_DIR / "PER_INSTANCE_RESULTS.csv")
    hq_pir = pir[pir["model_tag"] == "hq_sam2"].set_index("instance_id")

    cohort_boxes_map = {
        str(r["image_id"]): json.loads(r["boxes_xyxy_json"])
        for _, r in cohort_df.iterrows()
    }
    inst_map = {str(r["instance_id"]): r for _, r in inst_df.iterrows()}
    run_hq_map = {str(iid): str(r["mask_saved_path"]) for iid, r in run_hq.iterrows()}

    comp_rows = []
    audit_rows = []

    grouped = inst_df.groupby("image_id", sort=False)
    total_imgs = len(grouped)

    for img_idx, (img_id, grp) in enumerate(grouped, start=1):
        grp = grp.sort_values("box_idx")
        r0 = grp.iloc[0]
        h, w = int(r0["height"]), int(r0["width"])
        cid = int(r0["class_id"])
        all_boxes = cohort_boxes_map[str(img_id)]

        gt_bgr = cv2.imread(str(r0["mask_path"]), cv2.IMREAD_COLOR)
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        seg_ids = decode_imagenets_mask(gt_rgb)
        ignore_mask = seg_ids == 1000
        valid_mask = ~ignore_mask
        gt_sem = seg_ids == cid
        other_fg = (seg_ids > 0) & (seg_ids != cid) & valid_mask

        # Exclusive peer target GT components for multi-target peer absorption checks
        _, gt_comp_labels = cv2.connectedComponents(gt_sem.astype(np.uint8), connectivity=8)
        gt_comp_hits = {}
        for b_i, (bx1, by1, bx2, by2) in enumerate(all_boxes):
            for cv_id in np.unique(gt_comp_labels[by1:by2, bx1:bx2]):
                if cv_id > 0:
                    gt_comp_hits.setdefault(int(cv_id), set()).add(b_i)
        exclusive_peer_gt = {}
        for b_i, (bx1, by1, bx2, by2) in enumerate(all_boxes):
            em = np.zeros((h, w), dtype=bool)
            for cv_id in np.unique(gt_comp_labels[by1:by2, bx1:bx2]):
                if cv_id > 0 and gt_comp_hits.get(int(cv_id)) == {b_i}:
                    em |= gt_comp_labels == int(cv_id)
            exclusive_peer_gt[b_i] = em

        box_masks = np.zeros((len(all_boxes), h, w), dtype=bool)
        for b_i, (bx1, by1, bx2, by2) in enumerate(all_boxes):
            box_masks[b_i, by1:by2, bx1:bx2] = True

        for _, row in grp.iterrows():
            iid = str(row["instance_id"])
            b_idx = int(row["box_idx"])
            pir_row = hq_pir.loc[iid]
            is_valid_t2 = int(pir_row["is_valid_tier2"])
            has_t1 = iid in t1_ver.index
            t1_gt = (
                (cv2.imread(str(t1_ver.loc[iid, "gt_mask_path"]), cv2.IMREAD_GRAYSCALE) > 0)
                if has_t1
                else None
            )

            own_box = box_masks[b_idx]
            neighbor_box = (
                np.any(np.delete(box_masks, b_idx, axis=0), axis=0)
                if len(all_boxes) > 1
                else np.zeros((h, w), dtype=bool)
            )
            excl_neighbor_box = neighbor_box & (~own_box)

            m_u8 = cv2.imread(run_hq_map[iid], cv2.IMREAD_UNCHANGED)
            m0 = m_u8 > 0
            total_area = int(m0.sum())

            # Strictly 1-pixel 8-connectivity on original undilated mask
            nc, labels, stats, centroids = cv2.connectedComponentsWithStats(
                m0.astype(np.uint8), connectivity=8
            )
            n_comps = max(0, nc - 1)
            if n_comps == 0:
                continue

            # Compute in-box area for every component via fast bincount
            tx1, ty1, tx2, ty2 = all_boxes[b_idx]
            in_box_counts = np.bincount(labels[ty1:ty2, tx1:tx2].ravel(), minlength=nc)

            comp_info = []
            for lbl_id in range(1, nc):
                area_px = int(stats[lbl_id, cv2.CC_STAT_AREA])
                in_box_px = int(in_box_counts[lbl_id])
                cx, cy = float(centroids[lbl_id, 0]), float(centroids[lbl_id, 1])
                bx = int(stats[lbl_id, cv2.CC_STAT_LEFT])
                by = int(stats[lbl_id, cv2.CC_STAT_TOP])
                bw = int(stats[lbl_id, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl_id, cv2.CC_STAT_HEIGHT])
                comp_info.append(
                    {
                        "cv_label": lbl_id,
                        "area_px": area_px,
                        "in_box_px": in_box_px,
                        "cx": cx,
                        "cy": cy,
                        "bbox": [bx, by, bx + bw, by + bh],
                    }
                )

            # Reference component selection: primarily by foreground pixel area within target bbox, tie-break by total area
            max_total_info = max(comp_info, key=lambda d: (d["area_px"], d["in_box_px"]))
            if any(d["in_box_px"] > 0 for d in comp_info):
                ref_info = max(comp_info, key=lambda d: (d["in_box_px"], d["area_px"]))
                ref_outside_box = 0
            else:
                ref_info = max_total_info
                ref_outside_box = 1

            ref_lbl = ref_info["cv_label"]
            ref_area = ref_info["area_px"]
            ref_in_box = ref_info["in_box_px"]
            ref_differs_global = int(ref_lbl != max_total_info["cv_label"])
            largest_comp_frac = float(ref_area / max(1, total_area))

            # Secondary components sorted by area descending
            sec_infos = sorted(
                [d for d in comp_info if d["cv_label"] != ref_lbl],
                key=lambda d: (-d["area_px"], -d["in_box_px"]),
            )
            ordered_infos = [ref_info] + sec_infos

            # Exact Euclidean distance from reference component on union bbox of m0
            if n_comps > 1:
                ys_m, xs_m = np.where(m0)
                uy1, uy2 = int(ys_m.min()), int(ys_m.max()) + 1
                ux1, ux2 = int(xs_m.min()), int(xs_m.max()) + 1
                ref_crop = labels[uy1:uy2, ux1:ux2] == ref_lbl
                edt_ref = distance_transform_edt(~ref_crop)
            else:
                uy1 = uy2 = ux1 = ux2 = 0
                edt_ref = None

            # Quality-review flags for reference selection
            qc_reasons = []
            if ref_differs_global:
                qc_reasons.append("REF_DIFFERS_FROM_GLOBAL_LARGEST")
            if ref_outside_box:
                qc_reasons.append("REF_ZERO_IN_TARGET_BOX")
            if (ref_in_box / max(1, ref_area)) < 0.50:
                qc_reasons.append("REF_LOW_BOX_OVERLAP_LT50")
            if largest_comp_frac < 0.50:
                qc_reasons.append("LARGEST_COMP_FRAC_LT50")
            if any(
                (s["in_box_px"] >= 0.80 * max(1, ref_in_box) and ref_in_box > 0)
                or (s["area_px"] >= 0.80 * ref_area)
                for s in sec_infos
            ):
                qc_reasons.append("NEAR_TIE_WITH_SECONDARY")
            if float(pir_row["pred_conf_api"]) < 0.70:
                qc_reasons.append("LOW_HQSAM2_CONF_LT70")

            # Compute C1 metrics for Largest-Component Assumption Audit
            c1_mask = labels == ref_lbl
            c1_other_px = int((c1_mask & other_fg).sum())
            c1_other_ratio = float(c1_other_px / max(1, ref_area))
            c1_excl_peer_px = int((c1_mask & excl_neighbor_box).sum())
            c1_excl_peer_ratio = float(c1_excl_peer_px / max(1, ref_area))

            n_peer_gt_cap = 0
            if len(all_boxes) > 1:
                for j_i in range(len(all_boxes)):
                    if j_i == b_idx:
                        continue
                    ej = exclusive_peer_gt[j_i]
                    ej_a = int(ej.sum())
                    if ej_a >= 50 and (int((c1_mask & ej).sum()) / float(ej_a)) >= 0.25:
                        n_peer_gt_cap += 1

            if c1_excl_peer_ratio >= 0.25 or n_peer_gt_cap >= 1:
                qc_reasons.append("REF_PEER_BOX_OR_OBJECT_INTRUSION")
            ref_qc_flag = int(len(qc_reasons) > 0)

            # Determine Reference GT precision/IoU for audit
            if has_t1:
                c1_v = c1_mask & valid_mask
                gt_v = t1_gt & valid_mask
                tp_c1 = int((c1_v & gt_v).sum())
                fp_c1 = int((c1_v & (~gt_v)).sum())
                fn_c1 = int(((~c1_v) & gt_v).sum())
                c1_prec = float(tp_c1 / (tp_c1 + fp_c1)) if (tp_c1 + fp_c1) > 0 else 0.0
                c1_rec = float(tp_c1 / (tp_c1 + fn_c1)) if (tp_c1 + fn_c1) > 0 else 0.0
                c1_iou = float(tp_c1 / (tp_c1 + fp_c1 + fn_c1)) if (tp_c1 + fp_c1 + fn_c1) > 0 else 0.0
            elif is_valid_t2:
                # Compare C1 against box-constrained GT (and unclipped sem for single-target)
                gt_t2 = (gt_sem if len(all_boxes) == 1 else (gt_sem & own_box)) & valid_mask
                c1_v = c1_mask & valid_mask
                tp_c1 = int((c1_v & gt_t2).sum())
                fp_c1 = int((c1_v & (~gt_t2)).sum())
                fn_c1 = int(((~c1_v) & gt_t2).sum())
                c1_prec = float(tp_c1 / (tp_c1 + fp_c1)) if (tp_c1 + fp_c1) > 0 else 0.0
                c1_rec = float(tp_c1 / (tp_c1 + fn_c1)) if (tp_c1 + fn_c1) > 0 else 0.0
                c1_iou = float(tp_c1 / (tp_c1 + fp_c1 + fn_c1)) if (tp_c1 + fp_c1 + fn_c1) > 0 else 0.0
            else:
                c1_prec = c1_rec = c1_iou = np.nan

            if np.isfinite(c1_prec):
                if c1_prec < 0.30:
                    if (
                        c1_other_ratio >= 0.25
                        or n_peer_gt_cap >= 1
                        or c1_excl_peer_ratio >= 0.25
                        or float(row["other_fg_in_box_ratio"]) >= 0.15
                    ):
                        audit_cat = "NEIGHBORING_OBJECT"
                    else:
                        audit_cat = "INCORRECT_SEGMENTATION_REGION"
                elif c1_prec < 0.80 or c1_other_ratio >= 0.10 or n_peer_gt_cap >= 1:
                    audit_cat = "COMBINATION_TARGET_AND_UNWANTED"
                elif c1_iou < 0.50:
                    audit_cat = "PARTIAL_TARGET_UNDERSEGMENTED"
                else:
                    audit_cat = "VALID_TARGET_OBJECT"
            else:
                audit_cat = "ANNOTATION_MISMATCH_EXCLUDED"

            audit_rows.append(
                {
                    "instance_id": iid,
                    "image_id": img_id,
                    "box_idx": b_idx,
                    "wnid": row["wnid"],
                    "class_name": row["class_name"],
                    "num_target_boxes": len(all_boxes),
                    "is_tier1_verified": int(has_t1),
                    "tier1_stratum": str(t1_ver.loc[iid, "stratum"]) if has_t1 else "",
                    "is_valid_tier2": is_valid_t2,
                    "annotation_mismatch_type": pir_row["annotation_mismatch_type"],
                    "num_components": n_comps,
                    "ref_cv_label": ref_lbl,
                    "ref_area_px": ref_area,
                    "total_pred_area_px": total_area,
                    "largest_component_fraction": largest_comp_frac,
                    "ref_differs_from_global_largest": ref_differs_global,
                    "ref_zero_in_box": ref_outside_box,
                    "ref_box_overlap_ratio": float(ref_in_box / max(1, ref_area)),
                    "hq_sam2_conf": float(pir_row["pred_conf_api"]),
                    "c1_precision": c1_prec,
                    "c1_recall": c1_rec,
                    "c1_iou": c1_iou,
                    "c1_other_cat_overlap_ratio": c1_other_ratio,
                    "c1_excl_peer_box_ratio": c1_excl_peer_ratio,
                    "c1_n_peer_disjoint_gt_captured": n_peer_gt_cap,
                    "ref_qc_review_flag": ref_qc_flag,
                    "ref_qc_reasons": ";".join(qc_reasons),
                    "audit_category": audit_cat,
                }
            )

            # Record per-component metadata
            for rank_i, cinfo in enumerate(ordered_infos, start=1):
                lbl_id = cinfo["cv_label"]
                bx, by, bx2, by2 = cinfo["bbox"]
                area_px = cinfo["area_px"]
                in_box_px = cinfo["in_box_px"]
                is_ref = int(lbl_id == ref_lbl)

                sub_mask = labels[by:by2, bx:bx2] == lbl_id
                d_min = (
                    0.0
                    if is_ref
                    else float(edt_ref[by - uy1 : by2 - uy1, bx - ux1 : bx2 - ux1][sub_mask].min())
                )
                c_dist = (
                    0.0
                    if is_ref
                    else float(np.hypot(cinfo["cx"] - ref_info["cx"], cinfo["cy"] - ref_info["cy"]))
                )
                norm_dist = float(d_min / max(1.0, np.sqrt(float(ref_area))))

                nb_px = int(neighbor_box[by:by2, bx:bx2][sub_mask].sum()) if len(all_boxes) > 1 else 0
                ex_nb_px = int(excl_neighbor_box[by:by2, bx:bx2][sub_mask].sum()) if len(all_boxes) > 1 else 0
                touches_border = int(bx == 0 or by == 0 or bx2 == w or by2 == h)

                t1_ov_px = int(t1_gt[by:by2, bx:bx2][sub_mask].sum()) if has_t1 else np.nan
                sem_ov_px = int(gt_sem[by:by2, bx:bx2][sub_mask].sum())
                box_gt_ov_px = int((gt_sem[by:by2, bx:bx2] & own_box[by:by2, bx:bx2])[sub_mask].sum())
                oth_ov_px = int(other_fg[by:by2, bx:bx2][sub_mask].sum())
                ign_ov_px = int(ignore_mask[by:by2, bx:bx2][sub_mask].sum())

                comp_rows.append(
                    {
                        "component_id": f"{iid}__comp_{rank_i:03d}",
                        "instance_id": iid,
                        "image_id": img_id,
                        "box_idx": b_idx,
                        "wnid": row["wnid"],
                        "class_name": row["class_name"],
                        "width": w,
                        "height": h,
                        "num_target_boxes": len(all_boxes),
                        "is_multi_target": int(len(all_boxes) >= 2),
                        "is_tier1_verified": int(has_t1),
                        "is_valid_tier2": is_valid_t2,
                        "comp_rank": rank_i,
                        "is_reference": is_ref,
                        "cv_label": lbl_id,
                        "ref_cv_label": ref_lbl,
                        "num_components_in_instance": n_comps,
                        "total_pred_area_px": total_area,
                        "ref_area_px": ref_area,
                        "ref_bbox_xyxy_json": json.dumps(ref_info["bbox"]),
                        "component_area_px": area_px,
                        "component_bbox_xyxy_json": json.dumps(cinfo["bbox"]),
                        "component_centroid_x": cinfo["cx"],
                        "component_centroid_y": cinfo["cy"],
                        "relative_component_area": float(area_px / max(1, total_area)),
                        "largest_component_fraction": largest_comp_frac,
                        "distance_from_ref_px": d_min,
                        "centroid_distance_from_ref_px": c_dist,
                        "normalized_distance_to_ref": norm_dist,
                        "within_2px_of_ref": int((not is_ref) and (d_min <= 2.0 + 1e-6)),
                        "within_3px_of_ref": int((not is_ref) and (d_min <= 3.0 + 1e-6)),
                        "overlap_with_target_box_px": in_box_px,
                        "overlap_with_target_box_ratio": float(in_box_px / max(1, area_px)),
                        "overlap_with_neighbor_box_px": nb_px,
                        "overlap_with_neighbor_box_ratio": float(nb_px / max(1, area_px)),
                        "exclusive_neighbor_box_overlap_px": ex_nb_px,
                        "touches_image_boundary": touches_border,
                        "is_tiny_lt10px": int(area_px < 10),
                        "is_small_10_49px": int(10 <= area_px < 50),
                        "is_ge25px": int(area_px >= 25),
                        "is_ge50px": int(area_px >= 50),
                        "ref_qc_review_flag": ref_qc_flag,
                        "ref_qc_reasons": ";".join(qc_reasons),
                        "t1_gt_overlap_px": t1_ov_px,
                        "t1_gt_overlap_ratio": (float(t1_ov_px / area_px) if has_t1 else np.nan),
                        "t2_sem_gt_overlap_px": sem_ov_px,
                        "t2_sem_gt_overlap_ratio": float(sem_ov_px / max(1, area_px)),
                        "t2_box_gt_overlap_px": box_gt_ov_px,
                        "t2_box_gt_overlap_ratio": float(box_gt_ov_px / max(1, area_px)),
                        "other_cat_gt_overlap_px": oth_ov_px,
                        "other_cat_gt_overlap_ratio": float(oth_ov_px / max(1, area_px)),
                        "ignore_gt_overlap_px": ign_ov_px,
                        "diff_partially_occluded": int(row["diff_partially_occluded"]),
                        "diff_fur_feather_fine": int(row["diff_fur_feather_fine"]),
                        "diff_thin_structure": int(row["diff_thin_structure"]),
                        "any_box_overlap": int(row["any_box_overlap"]),
                    }
                )

        if img_idx % 200 == 0 or img_idx == total_imgs:
            print(f"[Exp B] Processed {img_idx}/{total_imgs} images ({len(comp_rows)} components) in {time.perf_counter() - t0:.1f}s", flush=True)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(base_dir / "COMPONENT_METADATA.csv", index=False)

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(ROOT_DIR / "LARGEST_COMPONENT_AUDIT.csv", index=False)

    print("\n--- Largest-Component Audit Summary ---", flush=True)
    print("Tier-1 (N=153):", audit_df[audit_df["is_tier1_verified"] == 1]["audit_category"].value_counts().to_dict(), flush=True)
    print("Tier-2 Valid (N=2145):", audit_df[audit_df["is_valid_tier2"] == 1]["audit_category"].value_counts().to_dict(), flush=True)
    print("Ref QC flagged (all 2352):", int(audit_df["ref_qc_review_flag"].sum()), flush=True)

    # Render Largest-Component Audit QA sheets
    render_largest_comp_audit_sheets(
        audit_df, inst_map, cohort_boxes_map, run_hq_map, base_dir / "lca_audit_sheets"
    )

    # Select stratified component candidate pool for manual visual annotation (~220 components)
    # Strictly NO DINOv2 info used here — only geometric/GT strata & size strata!
    sec = comp_df[(comp_df["is_reference"] == 0) & (comp_df["is_valid_tier2"] == 1)].copy()
    rng = np.random.default_rng(42)

    chosen_ids = []
    chosen_set = set()

    def add_pool(pool_df: pd.DataFrame, max_take: int, max_per_img: int = 2):
        idxs = pool_df.index.tolist()
        rng.shuffle(idxs)
        img_cnt = {}
        taken = 0
        for idx in idxs:
            if taken >= max_take:
                break
            cid_str = str(sec.loc[idx, "component_id"])
            im = str(sec.loc[idx, "image_id"])
            if cid_str in chosen_set:
                continue
            if img_cnt.get(im, 0) >= max_per_img:
                continue
            chosen_ids.append(cid_str)
            chosen_set.add(cid_str)
            img_cnt[im] = img_cnt.get(im, 0) + 1
            taken += 1

    # 1. Tier-1 secondary components with area >= 15px (up to 70, covering both FG and BG)
    t1_sec = sec[(sec["is_tier1_verified"] == 1) & (sec["component_area_px"] >= 15)]
    add_pool(t1_sec[t1_sec["t1_gt_overlap_ratio"] >= 0.50], 35, max_per_img=3)
    add_pool(t1_sec[t1_sec["t1_gt_overlap_ratio"] < 0.20], 35, max_per_img=3)

    # 2. Occluded / far genuine parts (area >= 25, semantic GT >= 0.60, distance >= 5px)
    add_pool(
        sec[(sec["component_area_px"] >= 25) & (sec["t2_sem_gt_overlap_ratio"] >= 0.60) & (sec["distance_from_ref_px"] >= 5.0)],
        40,
        max_per_img=2,
    )

    # 3. Other-object / neighboring-box overlap cases (other_cat >= 0.30 or exclusive_neighbor_box_overlap_px >= 20)
    add_pool(
        sec[(sec["component_area_px"] >= 25) & ((sec["other_cat_gt_overlap_ratio"] >= 0.30) | (sec["exclusive_neighbor_box_overlap_px"] >= 20))],
        40,
        max_per_img=2,
    )

    # 4. Multi-target same-class peer objects (is_multi_target==1, sem_gt >= 0.50, outside own box or in neighbor box)
    add_pool(
        sec[(sec["component_area_px"] >= 25) & (sec["is_multi_target"] == 1) & (sec["overlap_with_neighbor_box_ratio"] >= 0.30) & (sec["t2_box_gt_overlap_ratio"] < 0.20)],
        25,
        max_per_img=2,
    )

    # 5. Unwanted background blobs >= 50px (sem_gt == 0 and other_cat == 0)
    add_pool(
        sec[(sec["component_area_px"] >= 50) & (sec["t2_sem_gt_overlap_ratio"] == 0.0) & (sec["other_cat_gt_overlap_ratio"] == 0.0)],
        35,
        max_per_img=2,
    )

    # 6. Small components (10..24px) to test insufficient visual information
    add_pool(
        sec[(sec["component_area_px"] >= 10) & (sec["component_area_px"] < 25)],
        30,
        max_per_img=2,
    )

    cand_df = sec[sec["component_id"].isin(chosen_set)].copy()
    cand_df["cand_cv_label"] = cand_df["cv_label"]
    cand_df = cand_df.sort_values(["image_id", "component_id"]).reset_index(drop=True)
    cand_df.to_csv(base_dir / "COMPONENT_QA_CANDIDATES.csv", index=False)

    n_sheets = render_component_qa_sheets(
        cand_df, inst_map, cohort_boxes_map, run_hq_map, base_dir / "component_qa_sheets", per_sheet=10
    )
    print(
        f"[Exp B] Selected {len(cand_df)} component candidates across {cand_df['image_id'].nunique()} images; "
        f"rendered {n_sheets} QA sheets in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
