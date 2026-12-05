"""Compute Tier-1 verified instance metrics, Tier-2 box-constrained metrics, duplicate extraction, confidence correlation, and paired bootstrap CIs."""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from common_metrics import compute_image_metrics, decode_imagenets_mask, paired_bootstrap_ci


def compute_box_iou_xyxy(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_box_containment(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    return float(inter / min(max(1, (ax2 - ax1) * (ay2 - ay1)), max(1, (bx2 - bx1) * (by2 - by1))))


def roc_auc_binary(y_true_bad: np.ndarray, score_good: np.ndarray) -> float:
    """Compute ROC-AUC for predicting success (1 - y_true_bad) from score_good via rank Mann-Whitney U."""
    y_pos = 1 - y_true_bad.astype(int)
    if len(np.unique(y_pos)) < 2 or np.std(score_good) < 1e-12:
        return 0.5
    ranks = stats.rankdata(score_good)
    n_pos = int((y_pos == 1).sum())
    n_neg = int((y_pos == 0).sum())
    u = float(ranks[y_pos == 1].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def corr_stats(scores: np.ndarray, iou_vals: np.ndarray, fail_vals: np.ndarray) -> Dict[str, float]:
    valid = np.isfinite(scores) & np.isfinite(iou_vals)
    s = scores[valid]
    y = iou_vals[valid]
    f = fail_vals[valid]
    if len(s) < 5 or np.std(s) < 1e-12:
        return {
            "n": int(len(s)),
            "std_score": float(np.std(s)) if len(s) > 0 else 0.0,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
            "auc_success": 0.5,
            "fail_rate_bot10": float(np.mean(f)) if len(f) else np.nan,
            "fail_rate_top50": float(np.mean(f)) if len(f) else np.nan,
        }
    pr, pp = stats.pearsonr(s, y)
    sr, sp = stats.spearmanr(s, y)
    q10 = np.quantile(s, 0.10)
    q50 = np.quantile(s, 0.50)
    bot_mask = s <= q10
    top_mask = s >= q50
    return {
        "n": int(len(s)),
        "std_score": float(np.std(s)),
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_rho": float(sr),
        "spearman_p": float(sp),
        "auc_success": roc_auc_binary(f, s),
        "fail_rate_bot10": float(np.mean(f[bot_mask])) if bot_mask.any() else np.nan,
        "fail_rate_top50": float(np.mean(f[top_mask])) if top_mask.any() else np.nan,
    }


def classify_annotation_mismatch(row: pd.Series, tier1_reject_reasons: Dict[str, str]) -> Tuple[int, str, str]:
    iid = str(row["instance_id"])
    reasons = []
    # Objective semantic-vs-bbox mismatch definitions
    if int(row["gt_sem_in_box_pixels"]) == 0:
        reasons.append("UNANNOTATED_INSTANCE_IN_SEMANTIC_GT")
    elif int(row["gt_sem_in_box_pixels"]) < 50 and float(row["gt_fill_ratio_of_box"]) < 0.01:
        reasons.append("SPARSE_UNANNOTATED_GT_FRAGMENT")

    if float(row["other_fg_in_box_ratio"]) >= 0.20 and float(row["gt_fill_ratio_of_box"]) < 0.05:
        reasons.append("CO_CATEGORY_BOX_DOMINANCE")

    if int(row["is_multi_target"]) == 0:
        cov = float(row["gt_sem_in_box_pixels"]) / max(1.0, float(row["gt_sem_img_pixels"]))
        if cov < 0.70:
            reasons.append("SINGLE_TARGET_GT_EXTENDS_OUTSIDE_BOX")

    if iid in tier1_reject_reasons:
        msg = tier1_reject_reasons[iid]
        if "annotation mismatch" in msg.lower() or "mislabeled" in msg.lower() or "tail tip" in msg.lower() or "detached" in msg.lower():
            reasons.append("TIER1_VISUAL_QA_DEFECT")

    if not reasons:
        return 0, "VALID", ""
    detail_parts = []
    if iid in tier1_reject_reasons:
        detail_parts.append(tier1_reject_reasons[iid])
    if "UNANNOTATED_INSTANCE_IN_SEMANTIC_GT" in reasons:
        detail_parts.append(f"gt_sem_in_box=0 (box_area={int(row['box_area_pixels'])}px)")
    if "CO_CATEGORY_BOX_DOMINANCE" in reasons:
        detail_parts.append(
            f"other_fg_ratio={row['other_fg_in_box_ratio']:.3f}, target_fill={row['gt_fill_ratio_of_box']:.3f}"
        )
    if "SINGLE_TARGET_GT_EXTENDS_OUTSIDE_BOX" in reasons:
        cov = float(row["gt_sem_in_box_pixels"]) / max(1.0, float(row["gt_sem_img_pixels"]))
        detail_parts.append(f"only {cov*100:.1f}% of semantic GT inside XML box")
    return 1, reasons[0], "; ".join(detail_parts)


def main():
    base_dir = ROOT_DIR / "outputs" / "instance_eval"
    inst_df = pd.read_csv(base_dir / "INSTANCE_MANIFEST.csv")
    cohort_df = pd.read_csv(base_dir / "IMAGE_COHORT.csv").set_index("image_id")
    t1_ver = pd.read_csv(base_dir / "TIER1_VERIFIED.csv").set_index("instance_id")
    qa_log = pd.read_csv(base_dir / "TIER1_QA_LOG.csv")
    tier1_reject_reasons = {
        r["instance_id"]: r["qa_note"]
        for _, r in qa_log[qa_log["verified_keep"] == 0].iterrows()
    }

    models = [("hq_sam2", "HQ-SAM 2"), ("sam3_1_pvs", "SAM 3.1 (PVS)")]
    run_dfs = {}
    for mtag, _ in models:
        run_dfs[mtag] = pd.read_csv(base_dir / f"{mtag}_instance_run.csv").set_index("instance_id")

    # Classify annotation mismatches per instance
    mm_flags, mm_types, mm_details = [], [], []
    for _, r in inst_df.iterrows():
        flg, typ, det = classify_annotation_mismatch(r, tier1_reject_reasons)
        mm_flags.append(flg)
        mm_types.append(typ)
        mm_details.append(det)
    inst_df["annotation_mismatch_flag"] = mm_flags
    inst_df["annotation_mismatch_type"] = mm_types
    inst_df["annotation_mismatch_detail"] = mm_details
    inst_df["is_valid_tier2"] = (inst_df["annotation_mismatch_flag"] == 0).astype(int)

    # Preload per-image GT arrays & verify saved mask/foreground integrity + pairwise overlap per image
    grouped = inst_df.groupby("image_id", sort=False)
    per_instance_records = []
    pair_rows = []
    rgb_check_failures = 0

    for img_id, grp in grouped:
        grp = grp.sort_values("box_idx")
        boxes = [json.loads(b) for b in grp["bbox_xyxy_json"].tolist()]
        iids = grp["instance_id"].tolist()
        k_boxes = len(iids)
        r0 = grp.iloc[0]
        h, w = int(r0["height"]), int(r0["width"])
        cid = int(r0["class_id"])

        with Image.open(r0["image_path"]) as ip:
            img_rgb = np.array(ip.convert("RGB"))
        with Image.open(r0["mask_path"]) as mp:
            seg_ids = decode_imagenets_mask(np.array(mp.convert("RGB")))
        gt_sem = (seg_ids == cid)
        ignore_mask = (seg_ids == 1000)
        other_fg = (seg_ids > 0) & (seg_ids != cid) & (~ignore_mask)

        # Connected components of semantic GT that exclusively touch each box
        _, comp_labels = cv2.connectedComponents(gt_sem.astype(np.uint8), connectivity=8)
        comp_box_hits = {}
        for b_i, (x1, y1, x2, y2) in enumerate(boxes):
            for cv_id in np.unique(comp_labels[y1:y2, x1:x2]):
                if cv_id > 0:
                    comp_box_hits.setdefault(int(cv_id), set()).add(b_i)
        exclusive_comp_masks = {}
        for b_i, (x1, y1, x2, y2) in enumerate(boxes):
            em = np.zeros((h, w), dtype=bool)
            for cv_id in np.unique(comp_labels[y1:y2, x1:x2]):
                if cv_id > 0 and comp_box_hits.get(int(cv_id)) == {b_i}:
                    em |= (comp_labels == int(cv_id))
            exclusive_comp_masks[b_i] = em

        box_masks = np.zeros((k_boxes, h, w), dtype=bool)
        for b_i, (x1, y1, x2, y2) in enumerate(boxes):
            box_masks[b_i, y1:y2, x1:x2] = True

        # Load model predictions for all boxes in this image
        model_preds: Dict[str, List[np.ndarray]] = {}
        for mtag, mname in models:
            plist = []
            rdf = run_dfs[mtag]
            for iid in iids:
                rr = rdf.loc[iid]
                m_u8 = cv2.imread(str(rr["mask_saved_path"]), cv2.IMREAD_UNCHANGED)
                assert m_u8 is not None and m_u8.shape == (h, w), f"Invalid mask {rr['mask_saved_path']}"
                uniq = set(np.unique(m_u8).tolist())
                assert uniq.issubset({0, 1}), f"Non-binary mask values {uniq}"
                m_bool = (m_u8 == 1)

                # Verify extracted foreground RGB bit-for-bit preservation
                fg_bgr = cv2.imread(str(rr["fg_saved_path"]), cv2.IMREAD_COLOR)
                fg_rgb_loaded = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2RGB)
                expected_fg = np.zeros_like(img_rgb)
                expected_fg[m_bool] = img_rgb[m_bool]
                if not np.array_equal(fg_rgb_loaded, expected_fg):
                    rgb_check_failures += 1

                plist.append(m_bool)
            model_preds[mtag] = plist

        # Pairwise duplicate / overlap check across peer boxes in multi-target images
        peer_max_iou: Dict[str, List[float]] = {mtag: [0.0] * k_boxes for mtag, _ in models}
        peer_max_cont: Dict[str, List[float]] = {mtag: [0.0] * k_boxes for mtag, _ in models}
        if k_boxes >= 2:
            for i in range(k_boxes):
                for j in range(i + 1, k_boxes):
                    biou = compute_box_iou_xyxy(boxes[i], boxes[j])
                    bcont = compute_box_containment(boxes[i], boxes[j])
                    pair_rec = {
                        "image_id": img_id,
                        "wnid": r0["wnid"],
                        "class_name": r0["class_name"],
                        "num_target_boxes": k_boxes,
                        "box_i": i,
                        "box_j": j,
                        "instance_i": iids[i],
                        "instance_j": iids[j],
                        "box_iou": biou,
                        "box_containment": bcont,
                    }
                    keep_pair = False
                    for mtag, _ in models:
                        mi = model_preds[mtag][i]
                        mj = model_preds[mtag][j]
                        inter = int(np.logical_and(mi, mj).sum())
                        union = int(np.logical_or(mi, mj).sum())
                        ai, aj = int(mi.sum()), int(mj.sum())
                        miou = float(inter / union) if union > 0 else 0.0
                        mcont = float(inter / min(ai, aj)) if min(ai, aj) > 0 else 0.0
                        peer_max_iou[mtag][i] = max(peer_max_iou[mtag][i], miou)
                        peer_max_iou[mtag][j] = max(peer_max_iou[mtag][j], miou)
                        peer_max_cont[mtag][i] = max(peer_max_cont[mtag][i], mcont)
                        peer_max_cont[mtag][j] = max(peer_max_cont[mtag][j], mcont)
                        pair_rec[f"{mtag}_mask_iou"] = miou
                        pair_rec[f"{mtag}_mask_containment"] = mcont
                        pair_rec[f"{mtag}_area_i"] = ai
                        pair_rec[f"{mtag}_area_j"] = aj
                        if miou >= 0.30 or mcont >= 0.70 or biou >= 0.50:
                            keep_pair = True
                    if keep_pair:
                        pair_rows.append(pair_rec)

        # Compute per-instance evaluation metrics
        for b_i, (_, irow) in enumerate(grp.iterrows()):
            iid = str(irow["instance_id"])
            own_box = box_masks[b_i]
            other_boxes_excl = np.any(np.delete(box_masks, b_i, axis=0), axis=0) & (~own_box) if k_boxes > 1 else np.zeros((h, w), dtype=bool)

            # Tier-2 approximate box-constrained GT = (gt_sem & own_box), preserving ignore=1000
            gt_box_id = np.where(ignore_mask, 1000, np.where(gt_sem & own_box, 1, 0)).astype(np.int32)

            # Tier-1 verified true instance GT if applicable
            has_t1 = iid in t1_ver.index
            t1_stratum = str(t1_ver.loc[iid, "stratum"]) if has_t1 else ""
            if has_t1:
                t1_u8 = cv2.imread(str(t1_ver.loc[iid, "gt_mask_path"]), cv2.IMREAD_GRAYSCALE)
                t1_bool = (t1_u8 > 0)
                t1_id = np.where(ignore_mask, 1000, np.where(t1_bool, 1, 0)).astype(np.int32)
            else:
                t1_bool = None
                t1_id = None

            for mtag, mname in models:
                rr = run_dfs[mtag].loc[iid]
                m_pred = model_preds[mtag][b_i]
                pred_area = int(m_pred.sum())

                # Spill & intrusion metrics
                pred_in_own = int(np.logical_and(m_pred, own_box).sum())
                spill_out_ratio = float((pred_area - pred_in_own) / max(1, pred_area)) if pred_area > 0 else 0.0
                intrusion_peer_px = int(np.logical_and(m_pred, other_boxes_excl).sum())
                intrusion_peer_ratio = float(intrusion_peer_px / max(1, pred_area)) if pred_area > 0 else 0.0
                other_fg_hit_px = int(np.logical_and(m_pred, other_fg).sum())
                other_fg_pred_leak_ratio = float(other_fg_hit_px / max(1, pred_area)) if pred_area > 0 else 0.0

                # How many distinct disjoint peer GT objects did M_i capture (>=25% of exclusive peer GT component)?
                n_peer_disjoint_captured = 0
                if k_boxes > 1:
                    for j_i in range(k_boxes):
                        if j_i == b_i:
                            continue
                        ej = exclusive_comp_masks[j_i]
                        ej_area = int(ej.sum())
                        if ej_area >= 50:
                            if int(np.logical_and(m_pred, ej).sum()) / float(ej_area) >= 0.25:
                                n_peer_disjoint_captured += 1

                # Connected components count of predicted mask
                nc_p, cl_p = cv2.connectedComponents(m_pred.astype(np.uint8), connectivity=8)
                n_comp_ge25 = 0
                if nc_p > 1:
                    counts = np.bincount(cl_p.ravel())[1:]
                    n_comp_ge25 = int((counts >= 25).sum())

                # Tier 1 true instance metrics
                if has_t1:
                    m_t1 = compute_image_metrics(m_pred, t1_id, target_cid=1)
                    t1_metrics = {f"t1_{k}": v for k, v in m_t1.items() if k in ("iou", "dice", "precision", "recall", "boundary_iou", "boundary_f1", "fg_loss", "bg_leakage", "bg_fdr", "failure", "empty_or_error")}
                    t1_metrics["t1_gt_area_pixels"] = int(t1_bool.sum())
                else:
                    t1_metrics = {
                        "t1_iou": np.nan, "t1_dice": np.nan, "t1_precision": np.nan, "t1_recall": np.nan,
                        "t1_boundary_iou": np.nan, "t1_boundary_f1": np.nan, "t1_fg_loss": np.nan,
                        "t1_bg_leakage": np.nan, "t1_bg_fdr": np.nan, "t1_failure": np.nan,
                        "t1_empty_or_error": np.nan, "t1_gt_area_pixels": np.nan,
                    }

                # Tier 2 approximate box-constrained metrics (skip empty gt_box_id for valid subset, keep NaN/0 cleanly)
                has_t2_gt = int(irow["gt_sem_in_box_pixels"]) > 0
                if has_t2_gt:
                    m_t2_unc = compute_image_metrics(m_pred, gt_box_id, target_cid=1)
                    m_t2_box = compute_image_metrics(m_pred & own_box, gt_box_id, target_cid=1)
                else:
                    m_t2_unc = {k: np.nan for k in ("iou", "dice", "precision", "recall", "boundary_iou", "boundary_f1", "fg_loss", "bg_leakage", "failure")}
                    m_t2_box = {k: np.nan for k in ("iou", "dice", "precision", "recall", "boundary_iou", "boundary_f1", "fg_loss", "bg_leakage", "failure")}

                # Duplicate flags
                p_miou = peer_max_iou[mtag][b_i]
                p_mcont = peer_max_cont[mtag][b_i]
                is_dup_high = int(p_miou >= 0.70)
                is_dup_distinct = int(p_miou >= 0.50 and float(irow["max_peer_box_iou"]) < 0.30)
                is_subst_overlap = int(p_miou >= 0.30 or p_mcont >= 0.70)

                # Diagnostic error categories (on genuine valid non-mismatch instances)
                is_val2 = int(irow["is_valid_tier2"]) == 1
                ref_iou = m_t1["iou"] if has_t1 else (m_t2_box["iou"] if (is_val2 and has_t2_gt) else np.nan)
                ref_fg_loss = m_t1["fg_loss"] if has_t1 else (m_t2_box["fg_loss"] if (is_val2 and has_t2_gt) else np.nan)
                ref_prec = m_t1["precision"] if has_t1 else (m_t2_unc["precision"] if (is_val2 and has_t2_gt) else np.nan)

                err_wrong_object = int(np.isfinite(ref_iou) and ref_iou < 0.15 and pred_area > 0)
                err_multi_inst_merged = int(k_boxes > 1 and (n_peer_disjoint_captured >= 1 or intrusion_peer_ratio >= 0.15 or (p_miou >= 0.30 and float(irow["max_peer_box_iou"]) < 0.30)))
                err_missing_fg = int(np.isfinite(ref_fg_loss) and ref_fg_loss > 0.25)
                err_bg_contam = int((np.isfinite(ref_prec) and ref_prec < 0.80) or spill_out_ratio > 0.15)

                per_instance_records.append(
                    {
                        "model_tag": mtag,
                        "model": mname,
                        "instance_id": iid,
                        "image_id": img_id,
                        "box_idx": b_i,
                        "num_target_boxes": k_boxes,
                        "is_multi_target": int(k_boxes >= 2),
                        "wnid": irow["wnid"],
                        "class_id": cid,
                        "class_name": irow["class_name"],
                        "width": w,
                        "height": h,
                        "bbox_xyxy_json": irow["bbox_xyxy_json"],
                        "box_area_pixels": int(irow["box_area_pixels"]),
                        "box_area_ratio": float(irow["box_area_ratio"]),
                        "max_peer_box_iou": float(irow["max_peer_box_iou"]),
                        "max_peer_box_containment": float(irow["max_peer_box_containment"]),
                        "annotation_mismatch_flag": int(irow["annotation_mismatch_flag"]),
                        "annotation_mismatch_type": irow["annotation_mismatch_type"],
                        "is_valid_tier2": int(irow["is_valid_tier2"]),
                        "is_tier1_verified": int(has_t1),
                        "tier1_stratum": t1_stratum,
                        "pred_area_pixels": pred_area,
                        "pred_empty": int(pred_area == 0),
                        "spill_outside_own_box_ratio": spill_out_ratio,
                        "intrusion_peer_box_ratio": intrusion_peer_ratio,
                        "n_peer_disjoint_gt_captured": n_peer_disjoint_captured,
                        "other_fg_pred_leak_ratio": other_fg_pred_leak_ratio,
                        "num_pred_components": int(max(0, nc_p - 1)),
                        "num_pred_components_ge25px": n_comp_ge25,
                        "max_peer_mask_iou": p_miou,
                        "max_peer_mask_containment": p_mcont,
                        "is_duplicate_high_iou07": is_dup_high,
                        "is_duplicate_distinct_box_iou05": is_dup_distinct,
                        "is_substantial_overlap_03": is_subst_overlap,
                        "pred_conf_api": float(rr["pred_conf_api"]),
                        "pred_iou_raw": float(rr["pred_iou_raw"]),
                        "pred_iou_calibrated": float(rr["pred_iou_calibrated"]),
                        "pred_obj_score_logit": float(rr["pred_obj_score_logit"]) if pd.notna(rr["pred_obj_score_logit"]) else np.nan,
                        "pred_stability_score": float(rr["pred_stability_score"]),
                        "pred_mean_fg_prob": float(rr["pred_mean_fg_prob"]),
                        "img_total_time_ms": float(rr["img_total_time_ms"]),
                        "box_decode_ms": float(rr["box_decode_ms"]),
                        "amortized_instance_ms": float(rr["amortized_instance_ms"]),
                        "peak_vram_mb": float(rr["peak_vram_mb_cum"]),
                        **t1_metrics,
                        "t2_gt_box_pixels": int(irow["gt_sem_in_box_pixels"]),
                        "t2_box_iou": m_t2_box["iou"],
                        "t2_box_dice": m_t2_box["dice"],
                        "t2_box_precision": m_t2_box["precision"],
                        "t2_box_recall": m_t2_box["recall"],
                        "t2_box_boundary_iou": m_t2_box["boundary_iou"],
                        "t2_box_boundary_f1": m_t2_box["boundary_f1"],
                        "t2_box_fg_loss": m_t2_box["fg_loss"],
                        "t2_box_bg_leakage": m_t2_box["bg_leakage"],
                        "t2_box_failure": m_t2_box["failure"],
                        "t2_unclipped_iou": m_t2_unc["iou"],
                        "t2_unclipped_precision": m_t2_unc["precision"],
                        "t2_unclipped_recall": m_t2_unc["recall"],
                        "t2_unclipped_fg_loss": m_t2_unc["fg_loss"],
                        "t2_unclipped_bg_leakage": m_t2_unc["bg_leakage"],
                        "t2_unclipped_failure": m_t2_unc["failure"],
                        "err_wrong_object": err_wrong_object,
                        "err_multi_instance_merged": err_multi_inst_merged,
                        "err_missing_fg_parts": err_missing_fg,
                        "err_bg_contamination": err_bg_contam,
                    }
                )

    assert rgb_check_failures == 0, f"Bit-exact RGB preservation failed on {rgb_check_failures} PNGs!"
    print(f"Verified 100% binary mask format and bit-exact foreground RGB extraction across all {2 * len(inst_df)} instance PNGs.")

    pir_df = pd.DataFrame(per_instance_records)
    pir_df.to_csv(ROOT_DIR / "PER_INSTANCE_RESULTS.csv", index=False)

    # Write ANNOTATION_MISMATCHES.csv combining both models' metrics on flagged boxes
    mm_inst = inst_df[inst_df["annotation_mismatch_flag"] == 1].copy()
    hq_sub = pir_df[pir_df["model_tag"] == "hq_sam2"].set_index("instance_id")
    s3_sub = pir_df[pir_df["model_tag"] == "sam3_1_pvs"].set_index("instance_id")
    mm_inst["hq_sam2_pred_area"] = mm_inst["instance_id"].map(hq_sub["pred_area_pixels"])
    mm_inst["sam3_1_pvs_pred_area"] = mm_inst["instance_id"].map(s3_sub["pred_area_pixels"])
    mm_inst["hq_sam2_conf_iou"] = mm_inst["instance_id"].map(hq_sub["pred_conf_api"])
    mm_inst["sam3_1_pvs_iou_cal"] = mm_inst["instance_id"].map(s3_sub["pred_iou_calibrated"])
    mm_inst["hq_sam2_t2_unclipped_iou"] = mm_inst["instance_id"].map(hq_sub["t2_unclipped_iou"])
    mm_inst["sam3_1_pvs_t2_unclipped_iou"] = mm_inst["instance_id"].map(s3_sub["t2_unclipped_iou"])
    mm_cols = [
        "instance_id", "image_id", "box_idx", "num_target_boxes", "wnid", "class_name",
        "bbox_xyxy_json", "box_area_pixels", "gt_sem_img_pixels", "gt_sem_in_box_pixels",
        "gt_fill_ratio_of_box", "other_fg_in_box_ratio", "annotation_mismatch_type",
        "annotation_mismatch_detail", "hq_sam2_pred_area", "sam3_1_pvs_pred_area",
        "hq_sam2_conf_iou", "sam3_1_pvs_iou_cal", "hq_sam2_t2_unclipped_iou", "sam3_1_pvs_t2_unclipped_iou",
    ]
    mm_inst[mm_cols].to_csv(ROOT_DIR / "ANNOTATION_MISMATCHES.csv", index=False)

    pd.DataFrame(pair_rows).to_csv(base_dir / "DUPLICATE_EXTRACTION_PAIRS.csv", index=False)

    # Aggregate INSTANCE_MODEL_COMPARISON.csv (multiple evaluation slices clearly distinguished!)
    comp_rows = []
    for mtag, mname in models:
        sub = pir_df[pir_df["model_tag"] == mtag]
        t1 = sub[sub["is_tier1_verified"] == 1]
        t1_s = t1[t1["tier1_stratum"] == "single_clean"]
        t1_md = t1[t1["tier1_stratum"] == "multi_disjoint"]
        t1_mo = t1[t1["tier1_stratum"] == "multi_overlap_split"]
        t2_val = sub[sub["is_valid_tier2"] == 1]
        t2_all_gt = sub[sub["t2_gt_box_pixels"] > 0]
        multi_sub = sub[sub["is_multi_target"] == 1]

        comp_rows.append(
            {
                "model_tag": mtag,
                "model": mname,
                # Tier 1 True Instance Evaluation (N=153)
                "t1_n_instances": len(t1),
                "t1_n_images": int(t1["image_id"].nunique()),
                "t1_miou": float(t1["t1_iou"].mean()),
                "t1_miou_std": float(t1["t1_iou"].std()),
                "t1_dice": float(t1["t1_dice"].mean()),
                "t1_boundary_iou": float(t1["t1_boundary_iou"].mean()),
                "t1_boundary_f1": float(t1["t1_boundary_f1"].mean()),
                "t1_precision": float(t1["t1_precision"].mean()),
                "t1_recall": float(t1["t1_recall"].mean()),
                "t1_fg_loss": float(t1["t1_fg_loss"].mean()),
                "t1_bg_leakage": float(t1["t1_bg_leakage"].mean()),
                "t1_failure_rate": float(t1["t1_failure"].mean()),
                "t1_single_miou": float(t1_s["t1_iou"].mean()),
                "t1_multi_disjoint_miou": float(t1_md["t1_iou"].mean()),
                "t1_multi_overlap_miou": float(t1_mo["t1_iou"].mean()),
                "t1_multi_overlap_biou": float(t1_mo["t1_boundary_iou"].mean()),
                # Tier 2 Approximate Box-Constrained Evaluation (valid non-mismatch vs all with GT>0)
                "t2_valid_n": len(t2_val),
                "t2_box_iou_valid": float(t2_val["t2_box_iou"].mean()),
                "t2_box_biou_valid": float(t2_val["t2_box_boundary_iou"].mean()),
                "t2_box_fg_loss_valid": float(t2_val["t2_box_fg_loss"].mean()),
                "t2_box_fail_rate_valid": float(t2_val["t2_box_failure"].mean()),
                "t2_unclipped_iou_valid": float(t2_val["t2_unclipped_iou"].mean()),
                "t2_unclipped_prec_valid": float(t2_val["t2_unclipped_precision"].mean()),
                "t2_unclipped_fail_rate_valid": float(t2_val["t2_unclipped_failure"].mean()),
                "t2_raw_all_gt_unclipped_iou": float(t2_all_gt["t2_unclipped_iou"].mean()),
                # Cross-Box & Instance-Isolation Checks (all 2,352 / 1,928 multi boxes)
                "total_instances": len(sub),
                "empty_pred_count": int(sub["pred_empty"].sum()),
                "mean_spill_outside_box": float(sub["spill_outside_own_box_ratio"].mean()),
                "spill_gt15pct_rate": float((sub["spill_outside_own_box_ratio"] > 0.15).mean()),
                "multi_n_instances": len(multi_sub),
                "multi_intrusion_peer_box_mean": float(multi_sub["intrusion_peer_box_ratio"].mean()),
                "multi_peer_disjoint_captured_rate": float((multi_sub["n_peer_disjoint_gt_captured"] > 0).mean()),
                "multi_duplicate_high_iou07_rate": float(multi_sub["is_duplicate_high_iou07"].mean()),
                "multi_duplicate_distinct_box_iou05_rate": float(multi_sub["is_duplicate_distinct_box_iou05"].mean()),
                "multi_substantial_overlap_03_rate": float(multi_sub["is_substantial_overlap_03"].mean()),
                # Diagnostic breakdown rates on Tier-1 verified
                "t1_err_wrong_object_rate": float(t1["err_wrong_object"].mean()),
                "t1_err_multi_merged_rate": float(t1["err_multi_instance_merged"].mean()),
                "t1_err_missing_fg_rate": float(t1["err_missing_fg_parts"].mean()),
                "t1_err_bg_contam_rate": float(t1["err_bg_contamination"].mean()),
                # Latency & Memory
                "mean_img_time_ms": float(sub.drop_duplicates("image_id")["img_total_time_ms"].mean()),
                "mean_amortized_instance_ms": float(sub["amortized_instance_ms"].mean()),
                "mean_box_decode_ms": float(sub["box_decode_ms"].mean()),
                "peak_vram_mb": float(sub["peak_vram_mb"].max()),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(ROOT_DIR / "INSTANCE_MODEL_COMPARISON.csv", index=False)

    # Paired bootstrap on Tier-1 Verified (overall + 3 strata) & Tier-2 Valid
    hq_idx = pir_df[pir_df["model_tag"] == "hq_sam2"].set_index("instance_id")
    s3_idx = pir_df[pir_df["model_tag"] == "sam3_1_pvs"].set_index("instance_id")
    common_t1 = t1_ver.index.tolist()
    boot_rows = []
    slices = [
        ("tier1_all_verified", common_t1, ["t1_iou", "t1_dice", "t1_boundary_iou", "t1_boundary_f1", "t1_precision", "t1_recall", "t1_fg_loss", "t1_bg_leakage"]),
        ("tier1_single_clean", [i for i in common_t1 if t1_ver.loc[i, "stratum"] == "single_clean"], ["t1_iou", "t1_boundary_iou", "t1_fg_loss"]),
        ("tier1_multi_disjoint", [i for i in common_t1 if t1_ver.loc[i, "stratum"] == "multi_disjoint"], ["t1_iou", "t1_boundary_iou", "t1_fg_loss"]),
        ("tier1_multi_overlap_split", [i for i in common_t1 if t1_ver.loc[i, "stratum"] == "multi_overlap_split"], ["t1_iou", "t1_boundary_iou", "t1_fg_loss"]),
        ("tier2_valid_all", hq_idx.index[hq_idx["is_valid_tier2"] == 1].tolist(), ["t2_box_iou", "t2_box_boundary_iou", "t2_unclipped_iou", "t2_box_fg_loss", "spill_outside_own_box_ratio"]),
        ("multi_all_boxes", hq_idx.index[hq_idx["is_multi_target"] == 1].tolist(), ["max_peer_mask_iou", "intrusion_peer_box_ratio", "spill_outside_own_box_ratio"]),
    ]
    for s_name, ids, metrics_list in slices:
        for met in metrics_list:
            a = hq_idx.loc[ids, met].to_numpy(dtype=np.float64)
            b = s3_idx.loc[ids, met].to_numpy(dtype=np.float64)
            mask_ok = np.isfinite(a) & np.isfinite(b)
            obs, lo, hi, pval = paired_bootstrap_ci(a[mask_ok], b[mask_ok], n_boot=2000, seed=42)
            boot_rows.append(
                {
                    "slice": s_name,
                    "n": int(mask_ok.sum()),
                    "metric": met,
                    "hq_sam2_mean": float(a[mask_ok].mean()),
                    "sam3_1_pvs_mean": float(b[mask_ok].mean()),
                    "diff_hq2_minus_s31": obs,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "p_value_two_sided": pval,
                    "significant_005": int((lo > 0.0) or (hi < 0.0)),
                }
            )
    pd.DataFrame(boot_rows).to_csv(base_dir / "INSTANCE_PAIRED_BOOTSTRAP_CIS.csv", index=False)

    # Confidence correlation analysis
    conf_rows = []
    for mtag, mname in models:
        sub = pir_df[pir_df["model_tag"] == mtag]
        for ev_tier, df_ev, iou_c, fail_c in [
            ("tier1_verified", sub[sub["is_tier1_verified"] == 1], "t1_iou", "t1_failure"),
            ("tier2_valid", sub[sub["is_valid_tier2"] == 1], "t2_unclipped_iou", "t2_unclipped_failure"),
        ]:
            for sc_col in ["pred_conf_api", "pred_iou_raw", "pred_iou_calibrated", "pred_obj_score_logit", "pred_stability_score", "pred_mean_fg_prob"]:
                cs = corr_stats(df_ev[sc_col].to_numpy(dtype=float), df_ev[iou_c].to_numpy(dtype=float), df_ev[fail_c].to_numpy(dtype=float))
                conf_rows.append({"model_tag": mtag, "model": mname, "eval_tier": ev_tier, "score_signal": sc_col, **cs})
    pd.DataFrame(conf_rows).to_csv(base_dir / "CONFIDENCE_CORRELATION.csv", index=False)

    print("Saved INSTANCE_MODEL_COMPARISON.csv, PER_INSTANCE_RESULTS.csv, ANNOTATION_MISMATCHES.csv, and analysis tables.")


if __name__ == "__main__":
    main()
