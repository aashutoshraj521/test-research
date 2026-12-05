"""Experiment A: Boundary Preservation (D0, D1, D2, D3, D5, and a priori D_adapt) on Tier-1 and Tier-2."""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from common_metrics import decode_imagenets_mask, mask_to_boundary, mask_to_contour


VARIANTS = [
    ("D0", 0),
    ("D1", 1),
    ("D2", 2),
    ("D3", 3),
    ("D5", 5),
    ("D_adapt", -1),  # Pre-specified a priori rule: r=0 if area<4096, r=1 if 4096<=area<32768, r=2 if area>=32768
]


def adaptive_radius_rule(orig_area_px: int) -> int:
    """Pre-specified scale-adaptive dilation radius defined prior to evaluation."""
    if orig_area_px < 4096:
        return 0
    if orig_area_px < 32768:
        return 1
    return 2


def assign_size_bin(area_px: float) -> str:
    if not np.isfinite(area_px):
        return ""
    if area_px < 4096:
        return "small"
    if area_px < 32768:
        return "medium"
    return "large"


def dilate_exact_edt(mask: np.ndarray, max_r: int = 5) -> np.ndarray:
    """Compute exact Euclidean distance transform up to max_r using tight padded crop for bit-exact speed."""
    h, w = mask.shape
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.full((h, w), np.inf, dtype=np.float64)
    pad = max_r + 2
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    edt = np.full((h, w), float(max_r + 10), dtype=np.float32)
    edt[y1:y2, x1:x2] = distance_transform_edt(~mask[y1:y2, x1:x2]).astype(np.float32)
    return edt


def precompute_gt_boundary_cache(
    gt_mask: np.ndarray, valid_mask: np.ndarray
) -> Dict[str, object]:
    """Precompute GT boundary band, contour, and distance-to-contour once per instance."""
    h, w = gt_mask.shape
    b_gt = mask_to_boundary(gt_mask, dilation_ratio=0.02) & valid_mask
    gt_c = mask_to_contour(gt_mask) & valid_mask
    n_gt_c = int(gt_c.sum())
    dist_to_gt = (
        cv2.distanceTransform((~gt_c).astype(np.uint8), cv2.DIST_L2, 3)
        if n_gt_c > 0
        else None
    )
    tau = max(1.0, round(0.008 * np.sqrt(h * h + w * w)))
    return {
        "gt_v": gt_mask[valid_mask],
        "b_gt": b_gt,
        "gt_c": gt_c,
        "n_gt_c": n_gt_c,
        "dist_to_gt": dist_to_gt,
        "tau": tau,
        "valid_mask": valid_mask,
    }


def score_mask_against_cache(
    pred: np.ndarray,
    gt_mask: np.ndarray,
    gt_cache: Dict[str, object],
    failure_iou_threshold: float = 0.50,
) -> Dict[str, float]:
    """Score binary pred mask identically to common_metrics.compute_image_metrics using cached GT contours."""
    valid = gt_cache["valid_mask"]
    pred_v = pred[valid]
    gt_v = gt_cache["gt_v"]

    tp = int(np.logical_and(pred_v, gt_v).sum())
    fp = int(np.logical_and(pred_v, ~gt_v).sum())
    fn = int(np.logical_and(~pred_v, gt_v).sum())
    tn = int(np.logical_and(~pred_v, ~gt_v).sum())

    union = tp + fp + fn
    iou = float(tp / union) if union > 0 else 0.0
    dice = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fg_loss = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    bg_leakage = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    fg_contamination = 1.0 - precision if (tp + fp) > 0 else 1.0

    b_gt = gt_cache["b_gt"]
    b_pred = mask_to_boundary(pred, dilation_ratio=0.02) & valid
    b_inter = int(np.logical_and(b_gt, b_pred).sum())
    b_union = int(np.logical_or(b_gt, b_pred).sum())
    boundary_iou = float(b_inter / b_union) if b_union > 0 else 0.0

    pred_c = mask_to_contour(pred) & valid
    n_pred_c = int(pred_c.sum())
    n_gt_c = gt_cache["n_gt_c"]
    tau = gt_cache["tau"]
    if n_gt_c == 0 and n_pred_c == 0:
        boundary_f1 = 1.0
    elif n_gt_c == 0 or n_pred_c == 0:
        boundary_f1 = 0.0
    else:
        dist_to_pred = cv2.distanceTransform((~pred_c).astype(np.uint8), cv2.DIST_L2, 3)
        b_prec = float((gt_cache["dist_to_gt"][pred_c] <= tau).sum()) / float(n_pred_c)
        b_rec = float((dist_to_pred[gt_cache["gt_c"]] <= tau).sum()) / float(n_gt_c)
        boundary_f1 = (
            (2.0 * b_prec * b_rec / (b_prec + b_rec)) if (b_prec + b_rec) > 0.0 else 0.0
        )

    pred_area = int(pred.sum())
    is_deg = (pred_area == 0) or (pred_area == pred.size)
    is_fail = is_deg or (iou < failure_iou_threshold)

    return {
        "tp_px": tp,
        "fp_px": fp,
        "fn_px": fn,
        "tn_px": tn,
        "iou": iou,
        "dice": dice,
        "boundary_iou": boundary_iou,
        "boundary_f1": boundary_f1,
        "precision": precision,
        "recall": recall,
        "fg_loss": fg_loss,
        "bg_leakage": bg_leakage,
        "fg_contamination": fg_contamination,
        "failure": int(is_fail),
    }


def clustered_paired_bootstrap_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    Source-image-clustered paired bootstrap CI for mean(vals_a - vals_b).
    Resamples image clusters with replacement and evaluates ratio-of-cluster-sums estimator.
    """
    ok = np.isfinite(vals_a) & np.isfinite(vals_b)
    a = vals_a[ok].astype(np.float64)
    b = vals_b[ok].astype(np.float64)
    cl = np.asarray(cluster_ids)[ok]
    n_inst = len(a)
    if n_inst == 0:
        return {
            "n_instances": 0,
            "n_clusters": 0,
            "mean_a": np.nan,
            "mean_b": np.nan,
            "diff_a_minus_b": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "p_value_two_sided": np.nan,
            "stat_significant_005": 0,
        }

    diff = a - b
    uniq_cl, inv = np.unique(cl, return_inverse=True)
    n_cl = len(uniq_cl)
    cl_sum_diff = np.bincount(inv, weights=diff, minlength=n_cl).astype(np.float64)
    cl_cnt = np.bincount(inv, minlength=n_cl).astype(np.float64)

    obs_diff = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        idx = rng.integers(0, n_cl, size=(e - s, n_cl))
        num = cl_sum_diff[idx].sum(axis=1)
        den = cl_cnt[idx].sum(axis=1)
        boot_diffs[s:e] = num / den

    lo = float(np.quantile(boot_diffs, alpha / 2.0))
    hi = float(np.quantile(boot_diffs, 1.0 - alpha / 2.0))
    p_le = float(np.mean(boot_diffs <= 0.0))
    p_ge = float(np.mean(boot_diffs >= 0.0))
    pval = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "n_instances": int(n_inst),
        "n_clusters": int(n_cl),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "diff_a_minus_b": obs_diff,
        "ci95_low": lo,
        "ci95_high": hi,
        "p_value_two_sided": pval,
        "stat_significant_005": int((lo > 0.0) or (hi < 0.0)),
    }


def clustered_mean_ci(
    vals: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    ok = np.isfinite(vals)
    v = vals[ok].astype(np.float64)
    cl = np.asarray(cluster_ids)[ok]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    uniq_cl, inv = np.unique(cl, return_inverse=True)
    n_cl = len(uniq_cl)
    cl_sum = np.bincount(inv, weights=v, minlength=n_cl).astype(np.float64)
    cl_cnt = np.bincount(inv, minlength=n_cl).astype(np.float64)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 250):
        e = min(n_boot, s + 250)
        idx = rng.integers(0, n_cl, size=(e - s, n_cl))
        boot[s:e] = cl_sum[idx].sum(axis=1) / cl_cnt[idx].sum(axis=1)
    return float(np.mean(v)), float(np.quantile(boot, alpha / 2.0)), float(np.quantile(boot, 1.0 - alpha / 2.0))


def main():
    t0 = time.perf_counter()
    base_dir = ROOT_DIR / "outputs" / "instance_eval"
    inst_df = pd.read_csv(base_dir / "INSTANCE_MANIFEST.csv")
    t1_ver = pd.read_csv(base_dir / "TIER1_VERIFIED.csv").set_index("instance_id")
    run_hq = pd.read_csv(base_dir / "hq_sam2_instance_run.csv").set_index("instance_id")
    pir = pd.read_csv(ROOT_DIR / "PER_INSTANCE_RESULTS.csv")
    hq_pir = pir[pir["model_tag"] == "hq_sam2"].set_index("instance_id")

    records = []
    grouped = inst_df.groupby("image_id", sort=False)
    total_imgs = len(grouped)

    for img_idx, (img_id, grp) in enumerate(grouped, start=1):
        r0 = grp.iloc[0]
        h, w = int(r0["height"]), int(r0["width"])
        cid = int(r0["class_id"])

        gt_bgr = cv2.imread(str(r0["mask_path"]), cv2.IMREAD_COLOR)
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        seg_ids = decode_imagenets_mask(gt_rgb)
        ignore_mask = seg_ids == 1000
        valid_mask = ~ignore_mask
        gt_sem = seg_ids == cid

        for _, row in grp.iterrows():
            iid = str(row["instance_id"])
            pir_row = hq_pir.loc[iid]
            is_valid_t2 = int(pir_row["is_valid_tier2"])
            has_t1 = iid in t1_ver.index
            t1_stratum = str(t1_ver.loc[iid, "stratum"]) if has_t1 else ""

            m0_u8 = cv2.imread(str(run_hq.loc[iid, "mask_saved_path"]), cv2.IMREAD_UNCHANGED)
            m0 = m0_u8 > 0
            orig_area = int(m0.sum())

            x1, y1, x2, y2 = json.loads(row["bbox_xyxy_json"])
            own_box = np.zeros((h, w), dtype=bool)
            own_box[y1:y2, x1:x2] = True

            # Compute exact EDT once per instance (max radius = 5)
            edt = dilate_exact_edt(m0, max_r=5)

            # Precompute Tier-1 & Tier-2 GT caches
            if has_t1:
                t1_gt = cv2.imread(str(t1_ver.loc[iid, "gt_mask_path"]), cv2.IMREAD_GRAYSCALE) > 0
                t1_cache = precompute_gt_boundary_cache(t1_gt, valid_mask)
                t1_gt_area = int(t1_gt[valid_mask].sum())
            else:
                t1_gt = None
                t1_cache = None
                t1_gt_area = np.nan

            has_t2_gt = int(row["gt_sem_in_box_pixels"]) > 0
            if has_t2_gt:
                t2_gt_box = gt_sem & own_box
                t2_cache = precompute_gt_boundary_cache(t2_gt_box, valid_mask)
                if int(row["is_multi_target"]) == 0:
                    t2_single_cache = precompute_gt_boundary_cache(gt_sem, valid_mask)
                else:
                    t2_single_cache = None
            else:
                t2_gt_box = None
                t2_cache = None
                t2_single_cache = None

            d0_t1 = None
            d0_t2_unc = None
            d0_t2_box = None
            d0_t2_sfull = None

            for var_name, r_val in VARIANTS:
                r_used = adaptive_radius_rule(orig_area) if r_val < 0 else r_val
                m_dil = m0 if r_used == 0 else (edt <= float(r_used))
                ring = m_dil & (~m0)

                exp_area = int(m_dil.sum())
                add_px = int(ring.sum())
                area_inc_pct = 100.0 * add_px / max(1, orig_area)
                px_out_box = int((m_dil & (~own_box)).sum())
                add_out_box = int((ring & (~own_box)).sum())
                out_ring_pct = (100.0 * add_out_box / add_px) if add_px > 0 else np.nan
                out_total_pct = (100.0 * px_out_box / exp_area) if exp_area > 0 else 0.0
                touches_border = int(
                    m_dil[0, :].any() or m_dil[-1, :].any() or m_dil[:, 0].any() or m_dil[:, -1].any()
                )

                rec = {
                    "variant": var_name,
                    "radius_px": int(r_used),
                    "instance_id": iid,
                    "image_id": img_id,
                    "box_idx": int(row["box_idx"]),
                    "wnid": row["wnid"],
                    "class_id": cid,
                    "class_name": row["class_name"],
                    "width": w,
                    "height": h,
                    "num_target_boxes": int(row["num_target_boxes"]),
                    "is_multi_target": int(row["is_multi_target"]),
                    "is_valid_tier2": is_valid_t2,
                    "annotation_mismatch_type": pir_row["annotation_mismatch_type"],
                    "is_tier1_verified": int(has_t1),
                    "tier1_stratum": t1_stratum,
                    "diff_small": int(row["diff_small"]),
                    "diff_large": int(row["diff_large"]),
                    "diff_thin_structure": int(row["diff_thin_structure"]),
                    "diff_fur_feather_fine": int(row["diff_fur_feather_fine"]),
                    "diff_touch_boundary": int(row["diff_touch_boundary"]),
                    "diff_camouflaged": int(row["diff_camouflaged"]),
                    "diff_partially_occluded": int(row["diff_partially_occluded"]),
                    "pred_size_bin": assign_size_bin(orig_area),
                    "t1_size_bin": assign_size_bin(t1_gt_area) if has_t1 else "",
                    "t2_size_bin": assign_size_bin(float(row["gt_sem_in_box_pixels"])) if is_valid_t2 else "",
                    "orig_area_px": orig_area,
                    "expanded_area_px": exp_area,
                    "additional_retained_px": add_px,
                    "fg_area_increase_pct": area_inc_pct,
                    "pixels_outside_bbox": px_out_box,
                    "additional_pixels_outside_bbox": add_out_box,
                    "outside_bbox_ring_pct": out_ring_pct,
                    "outside_bbox_total_pct": out_total_pct,
                    "touches_image_border": touches_border,
                }

                # Tier-1 primary metrics
                if has_t1:
                    mt1 = score_mask_against_cache(m_dil, t1_gt, t1_cache)
                    if var_name == "D0":
                        d0_t1 = mt1
                    ring_val = ring & valid_mask
                    r_val_px = int(ring_val.sum())
                    r_fg_px = int((ring_val & t1_gt).sum())
                    r_bg_px = int((ring_val & (~t1_gt)).sum())
                    out_ring_val = ring_val & (~own_box)
                    rec.update(
                        {
                            "t1_gt_area_px": t1_gt_area,
                            "t1_tp_px": mt1["tp_px"],
                            "t1_fp_px": mt1["fp_px"],
                            "t1_fn_px": mt1["fn_px"],
                            "t1_tn_px": mt1["tn_px"],
                            "t1_iou": mt1["iou"],
                            "t1_dice": mt1["dice"],
                            "t1_boundary_iou": mt1["boundary_iou"],
                            "t1_boundary_f1": mt1["boundary_f1"],
                            "t1_precision": mt1["precision"],
                            "t1_recall": mt1["recall"],
                            "t1_fg_loss": mt1["fg_loss"],
                            "t1_bg_leakage": mt1["bg_leakage"],
                            "t1_fg_contamination": mt1["fg_contamination"],
                            "t1_failure": mt1["failure"],
                            "t1_ring_valid_px": r_val_px,
                            "t1_ring_fg_recovered_px": r_fg_px,
                            "t1_ring_bg_introduced_px": r_bg_px,
                            "t1_ring_fg_precision_pct": (100.0 * r_fg_px / r_val_px) if r_val_px > 0 else np.nan,
                            "t1_outside_box_ring_fg_px": int((out_ring_val & t1_gt).sum()),
                            "t1_outside_box_ring_bg_px": int((out_ring_val & (~t1_gt)).sum()),
                            "t1_delta_iou": mt1["iou"] - d0_t1["iou"],
                            "t1_delta_dice": mt1["dice"] - d0_t1["dice"],
                            "t1_delta_boundary_iou": mt1["boundary_iou"] - d0_t1["boundary_iou"],
                            "t1_delta_boundary_f1": mt1["boundary_f1"] - d0_t1["boundary_f1"],
                            "t1_delta_precision": mt1["precision"] - d0_t1["precision"],
                            "t1_delta_recall": mt1["recall"] - d0_t1["recall"],
                            "t1_delta_fg_loss": mt1["fg_loss"] - d0_t1["fg_loss"],
                            "t1_delta_bg_leakage": mt1["bg_leakage"] - d0_t1["bg_leakage"],
                            "t1_delta_fg_contamination": mt1["fg_contamination"] - d0_t1["fg_contamination"],
                            "t1_delta_failure": mt1["failure"] - d0_t1["failure"],
                        }
                    )
                else:
                    for k in [
                        "t1_gt_area_px", "t1_tp_px", "t1_fp_px", "t1_fn_px", "t1_tn_px",
                        "t1_iou", "t1_dice", "t1_boundary_iou", "t1_boundary_f1",
                        "t1_precision", "t1_recall", "t1_fg_loss", "t1_bg_leakage",
                        "t1_fg_contamination", "t1_failure", "t1_ring_valid_px",
                        "t1_ring_fg_recovered_px", "t1_ring_bg_introduced_px", "t1_ring_fg_precision_pct",
                        "t1_outside_box_ring_fg_px", "t1_outside_box_ring_bg_px",
                        "t1_delta_iou", "t1_delta_dice", "t1_delta_boundary_iou", "t1_delta_boundary_f1",
                        "t1_delta_precision", "t1_delta_recall", "t1_delta_fg_loss", "t1_delta_bg_leakage",
                        "t1_delta_fg_contamination", "t1_delta_failure",
                    ]:
                        rec[k] = np.nan

                # Tier-2 supplementary metrics
                if has_t2_gt:
                    mt2_u = score_mask_against_cache(m_dil, t2_gt_box, t2_cache)
                    mt2_b = score_mask_against_cache(m_dil & own_box, t2_gt_box, t2_cache)
                    if var_name == "D0":
                        d0_t2_unc = mt2_u
                        d0_t2_box = mt2_b
                    ring_val = ring & valid_mask
                    r_val_px = int(ring_val.sum())
                    r_fg_px = int((ring_val & t2_gt_box).sum())
                    r_bg_px = int((ring_val & (~t2_gt_box)).sum())
                    rec.update(
                        {
                            "t2_gt_box_px": int(row["gt_sem_in_box_pixels"]),
                            "t2_unclipped_iou": mt2_u["iou"],
                            "t2_unclipped_dice": mt2_u["dice"],
                            "t2_unclipped_boundary_iou": mt2_u["boundary_iou"],
                            "t2_unclipped_boundary_f1": mt2_u["boundary_f1"],
                            "t2_unclipped_precision": mt2_u["precision"],
                            "t2_unclipped_recall": mt2_u["recall"],
                            "t2_unclipped_fg_loss": mt2_u["fg_loss"],
                            "t2_unclipped_bg_leakage": mt2_u["bg_leakage"],
                            "t2_unclipped_fg_contamination": mt2_u["fg_contamination"],
                            "t2_unclipped_failure": mt2_u["failure"],
                            "t2_ring_valid_px": r_val_px,
                            "t2_ring_fg_recovered_px": r_fg_px,
                            "t2_ring_bg_introduced_px": r_bg_px,
                            "t2_ring_fg_precision_pct": (100.0 * r_fg_px / r_val_px) if r_val_px > 0 else np.nan,
                            "t2_box_iou": mt2_b["iou"],
                            "t2_box_dice": mt2_b["dice"],
                            "t2_box_boundary_iou": mt2_b["boundary_iou"],
                            "t2_box_boundary_f1": mt2_b["boundary_f1"],
                            "t2_box_precision": mt2_b["precision"],
                            "t2_box_recall": mt2_b["recall"],
                            "t2_box_fg_loss": mt2_b["fg_loss"],
                            "t2_box_bg_leakage": mt2_b["bg_leakage"],
                            "t2_box_fg_contamination": mt2_b["fg_contamination"],
                            "t2_box_failure": mt2_b["failure"],
                            "t2_delta_unclipped_iou": mt2_u["iou"] - d0_t2_unc["iou"],
                            "t2_delta_unclipped_boundary_iou": mt2_u["boundary_iou"] - d0_t2_unc["boundary_iou"],
                            "t2_delta_unclipped_fg_loss": mt2_u["fg_loss"] - d0_t2_unc["fg_loss"],
                            "t2_delta_unclipped_fg_contamination": mt2_u["fg_contamination"] - d0_t2_unc["fg_contamination"],
                            "t2_delta_box_iou": mt2_b["iou"] - d0_t2_box["iou"],
                        }
                    )
                    if t2_single_cache is not None:
                        mt2_sf = score_mask_against_cache(m_dil, gt_sem, t2_single_cache)
                        if var_name == "D0":
                            d0_t2_sfull = mt2_sf
                        sf_fg = int((ring_val & gt_sem).sum())
                        sf_bg = int((ring_val & (~gt_sem)).sum())
                        rec.update(
                            {
                                "t2_single_full_iou": mt2_sf["iou"],
                                "t2_single_full_dice": mt2_sf["dice"],
                                "t2_single_full_boundary_iou": mt2_sf["boundary_iou"],
                                "t2_single_full_boundary_f1": mt2_sf["boundary_f1"],
                                "t2_single_full_precision": mt2_sf["precision"],
                                "t2_single_full_recall": mt2_sf["recall"],
                                "t2_single_full_fg_loss": mt2_sf["fg_loss"],
                                "t2_single_full_bg_leakage": mt2_sf["bg_leakage"],
                                "t2_single_full_fg_contamination": mt2_sf["fg_contamination"],
                                "t2_single_full_failure": mt2_sf["failure"],
                                "t2_single_full_ring_fg_px": sf_fg,
                                "t2_single_full_ring_bg_px": sf_bg,
                                "t2_single_full_ring_fg_precision_pct": (100.0 * sf_fg / r_val_px) if r_val_px > 0 else np.nan,
                                "t2_single_full_outside_box_ring_fg_px": int((ring_val & (~own_box) & gt_sem).sum()),
                                "t2_single_full_delta_iou": mt2_sf["iou"] - d0_t2_sfull["iou"],
                            }
                        )
                    else:
                        for k in [
                            "t2_single_full_iou", "t2_single_full_dice", "t2_single_full_boundary_iou",
                            "t2_single_full_boundary_f1", "t2_single_full_precision", "t2_single_full_recall",
                            "t2_single_full_fg_loss", "t2_single_full_bg_leakage", "t2_single_full_fg_contamination",
                            "t2_single_full_failure", "t2_single_full_ring_fg_px", "t2_single_full_ring_bg_px",
                            "t2_single_full_ring_fg_precision_pct", "t2_single_full_outside_box_ring_fg_px",
                            "t2_single_full_delta_iou",
                        ]:
                            rec[k] = np.nan
                else:
                    for k in [
                        "t2_gt_box_px", "t2_unclipped_iou", "t2_unclipped_dice", "t2_unclipped_boundary_iou",
                        "t2_unclipped_boundary_f1", "t2_unclipped_precision", "t2_unclipped_recall",
                        "t2_unclipped_fg_loss", "t2_unclipped_bg_leakage", "t2_unclipped_fg_contamination",
                        "t2_unclipped_failure", "t2_ring_valid_px", "t2_ring_fg_recovered_px",
                        "t2_ring_bg_introduced_px", "t2_ring_fg_precision_pct", "t2_box_iou", "t2_box_dice",
                        "t2_box_boundary_iou", "t2_box_boundary_f1", "t2_box_precision", "t2_box_recall",
                        "t2_box_fg_loss", "t2_box_bg_leakage", "t2_box_fg_contamination", "t2_box_failure",
                        "t2_delta_unclipped_iou", "t2_delta_unclipped_boundary_iou",
                        "t2_delta_unclipped_fg_loss", "t2_delta_unclipped_fg_contamination",
                        "t2_delta_box_iou",
                        "t2_single_full_iou", "t2_single_full_dice", "t2_single_full_boundary_iou",
                        "t2_single_full_boundary_f1", "t2_single_full_precision", "t2_single_full_recall",
                        "t2_single_full_fg_loss", "t2_single_full_bg_leakage", "t2_single_full_fg_contamination",
                        "t2_single_full_failure", "t2_single_full_ring_fg_px", "t2_single_full_ring_bg_px",
                        "t2_single_full_ring_fg_precision_pct", "t2_single_full_outside_box_ring_fg_px",
                        "t2_single_full_delta_iou",
                    ]:
                        rec[k] = np.nan

                records.append(rec)

        if img_idx % 100 == 0 or img_idx == total_imgs:
            print(f"[Exp A] Processed {img_idx}/{total_imgs} images ({len(records)} variant-instance rows) in {time.perf_counter() - t0:.1f}s", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(ROOT_DIR / "PER_INSTANCE_DILATION_RESULTS.csv", index=False)

    # Sanity check D0 matches prior INSTANCE_MODEL_COMPARISON.csv
    t1_d0 = df[(df["variant"] == "D0") & (df["is_tier1_verified"] == 1)]
    print(
        f"Sanity D0 Tier-1 (N={len(t1_d0)}): mIoU={t1_d0['t1_iou'].mean():.6f}, "
        f"BIoU={t1_d0['t1_boundary_iou'].mean():.6f}, BF1={t1_d0['t1_boundary_f1'].mean():.6f}, "
        f"Dice={t1_d0['t1_dice'].mean():.6f}, Prec={t1_d0['t1_precision'].mean():.6f}, "
        f"Rec={t1_d0['t1_recall'].mean():.6f}, Fail={t1_d0['t1_failure'].mean():.6f}",
        flush=True,
    )

    # Aggregate DILATION_COMPARISON.csv
    comp_rows = []
    for var_name, r_val in VARIANTS:
        sub = df[df["variant"] == var_name]
        t1 = sub[sub["is_tier1_verified"] == 1]
        t2 = sub[sub["is_valid_tier2"] == 1]
        t2_sf = t2[t2["is_multi_target"] == 0]

        t1_ring_tot = int(t1["t1_ring_valid_px"].sum())
        t1_fg_tot = int(t1["t1_ring_fg_recovered_px"].sum())
        t1_bg_tot = int(t1["t1_ring_bg_introduced_px"].sum())
        t2_ring_tot = int(t2["t2_ring_valid_px"].sum())
        t2_fg_tot = int(t2["t2_ring_fg_recovered_px"].sum())
        t2_bg_tot = int(t2["t2_ring_bg_introduced_px"].sum())
        t2sf_ring_tot = int(t2_sf["t2_ring_valid_px"].sum())
        t2sf_fg_tot = int(t2_sf["t2_single_full_ring_fg_px"].sum())
        t2sf_bg_tot = int(t2_sf["t2_single_full_ring_bg_px"].sum())

        comp_rows.append(
            {
                "variant": var_name,
                "expansion_radius_spec": "adaptive(0/1/2)" if r_val < 0 else str(r_val),
                # Tier-1 Primary (N=153)
                "t1_n": len(t1),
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
                "t1_fg_contamination": float(t1["t1_fg_contamination"].mean()),
                "t1_failure_rate": float(t1["t1_failure"].mean()),
                "t1_delta_miou_vs_d0": float(t1["t1_delta_iou"].mean()),
                "t1_delta_boundary_iou_vs_d0": float(t1["t1_delta_boundary_iou"].mean()),
                "t1_delta_boundary_f1_vs_d0": float(t1["t1_delta_boundary_f1"].mean()),
                "t1_delta_fg_loss_vs_d0": float(t1["t1_delta_fg_loss"].mean()),
                "t1_delta_fg_contam_vs_d0": float(t1["t1_delta_fg_contamination"].mean()),
                "t1_additional_retained_px_total": int(t1["additional_retained_px"].sum()),
                "t1_additional_retained_px_mean": float(t1["additional_retained_px"].mean()),
                "t1_ring_fg_recovered_px_total": t1_fg_tot,
                "t1_ring_bg_introduced_px_total": t1_bg_tot,
                "t1_ring_fg_precision_micro_pct": (100.0 * t1_fg_tot / t1_ring_tot) if t1_ring_tot > 0 else np.nan,
                "t1_ring_fg_precision_macro_pct": float(t1["t1_ring_fg_precision_pct"].mean()) if t1["t1_ring_fg_precision_pct"].notna().any() else np.nan,
                "t1_fg_area_increase_pct_mean": float(t1["fg_area_increase_pct"].mean()),
                "t1_outside_bbox_ring_px_total": int(t1["additional_pixels_outside_bbox"].sum()),
                "t1_outside_bbox_ring_fg_px_total": int(t1["t1_outside_box_ring_fg_px"].sum()),
                "t1_outside_bbox_ring_bg_px_total": int(t1["t1_outside_box_ring_bg_px"].sum()),
                # Tier-2 Supplementary Valid (N=2,145)
                "t2_n": len(t2),
                "t2_n_images": int(t2["image_id"].nunique()),
                "t2_unclipped_miou": float(t2["t2_unclipped_iou"].mean()),
                "t2_unclipped_dice": float(t2["t2_unclipped_dice"].mean()),
                "t2_unclipped_boundary_iou": float(t2["t2_unclipped_boundary_iou"].mean()),
                "t2_unclipped_boundary_f1": float(t2["t2_unclipped_boundary_f1"].mean()),
                "t2_unclipped_precision": float(t2["t2_unclipped_precision"].mean()),
                "t2_unclipped_recall": float(t2["t2_unclipped_recall"].mean()),
                "t2_unclipped_fg_loss": float(t2["t2_unclipped_fg_loss"].mean()),
                "t2_unclipped_bg_leakage": float(t2["t2_unclipped_bg_leakage"].mean()),
                "t2_unclipped_fg_contam": float(t2["t2_unclipped_fg_contamination"].mean()),
                "t2_unclipped_failure_rate": float(t2["t2_unclipped_failure"].mean()),
                "t2_box_miou": float(t2["t2_box_iou"].mean()),
                "t2_box_boundary_iou": float(t2["t2_box_boundary_iou"].mean()),
                "t2_box_fg_loss": float(t2["t2_box_fg_loss"].mean()),
                "t2_box_fg_contam": float(t2["t2_box_fg_contamination"].mean()),
                "t2_ring_fg_recovered_px_total": t2_fg_tot,
                "t2_ring_bg_introduced_px_total": t2_bg_tot,
                "t2_ring_fg_precision_micro_pct": (100.0 * t2_fg_tot / t2_ring_tot) if t2_ring_tot > 0 else np.nan,
                "t2_fg_area_increase_pct_mean": float(t2["fg_area_increase_pct"].mean()),
                # Tier-2 Single-Target Unclipped Full-GT (N=420, free of multi-target box-clipping bias)
                "t2_single_full_n": len(t2_sf),
                "t2_single_full_miou": float(t2_sf["t2_single_full_iou"].mean()),
                "t2_single_full_boundary_iou": float(t2_sf["t2_single_full_boundary_iou"].mean()),
                "t2_single_full_boundary_f1": float(t2_sf["t2_single_full_boundary_f1"].mean()),
                "t2_single_full_fg_loss": float(t2_sf["t2_single_full_fg_loss"].mean()),
                "t2_single_full_fg_contam": float(t2_sf["t2_single_full_fg_contamination"].mean()),
                "t2_single_full_ring_fg_px_total": t2sf_fg_tot,
                "t2_single_full_ring_bg_px_total": t2sf_bg_tot,
                "t2_single_full_ring_fg_prec_micro_pct": (100.0 * t2sf_fg_tot / t2sf_ring_tot) if t2sf_ring_tot > 0 else np.nan,
                "t2_single_full_outside_box_ring_fg_px": int(t2_sf["t2_single_full_outside_box_ring_fg_px"].sum()),
                # All 2,352 Geometry Summary
                "all_n": len(sub),
                "all_additional_retained_px_total": int(sub["additional_retained_px"].sum()),
                "all_fg_area_increase_pct_mean": float(sub["fg_area_increase_pct"].mean()),
                "all_outside_bbox_ring_px_total": int(sub["additional_pixels_outside_bbox"].sum()),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(ROOT_DIR / "DILATION_COMPARISON.csv", index=False)

    # Size-stratified analysis (DILATION_SIZE_ANALYSIS.csv)
    size_rows = []
    t1_all = df[df["is_tier1_verified"] == 1]
    t2_all = df[df["is_valid_tier2"] == 1]
    t2_sf_all = t2_all[t2_all["is_multi_target"] == 0]

    tier1_slices = [
        ("tier1", "size_small_lt4096", lambda d: d["t1_size_bin"] == "small"),
        ("tier1", "size_medium_4k_32k", lambda d: d["t1_size_bin"] == "medium"),
        ("tier1", "size_large_ge32k", lambda d: d["t1_size_bin"] == "large"),
        ("tier1", "size_very_small_lt1024", lambda d: d["t1_gt_area_px"] < 1024),
        ("tier1", "thin_structure", lambda d: d["diff_thin_structure"] == 1),
        ("tier1", "non_thin", lambda d: d["diff_thin_structure"] == 0),
        ("tier1", "fur_feather", lambda d: d["diff_fur_feather_fine"] == 1),
        ("tier1", "single_clean", lambda d: d["tier1_stratum"] == "single_clean"),
        ("tier1", "multi_disjoint", lambda d: d["tier1_stratum"] == "multi_disjoint"),
        ("tier1", "multi_overlap_split", lambda d: d["tier1_stratum"] == "multi_overlap_split"),
    ]
    for tier_name, slice_name, pred_fn in tier1_slices:
        for var_name, _ in VARIANTS:
            sub = t1_all[(t1_all["variant"] == var_name) & pred_fn(t1_all)]
            ring_tot = int(sub["t1_ring_valid_px"].sum())
            fg_tot = int(sub["t1_ring_fg_recovered_px"].sum())
            bg_tot = int(sub["t1_ring_bg_introduced_px"].sum())
            size_rows.append(
                {
                    "eval_tier": tier_name,
                    "stratum": slice_name,
                    "variant": var_name,
                    "n_instances": len(sub),
                    "n_images": int(sub["image_id"].nunique()),
                    "miou": float(sub["t1_iou"].mean()),
                    "dice": float(sub["t1_dice"].mean()),
                    "boundary_iou": float(sub["t1_boundary_iou"].mean()),
                    "boundary_f1": float(sub["t1_boundary_f1"].mean()),
                    "precision": float(sub["t1_precision"].mean()),
                    "recall": float(sub["t1_recall"].mean()),
                    "fg_loss": float(sub["t1_fg_loss"].mean()),
                    "bg_leakage": float(sub["t1_bg_leakage"].mean()),
                    "fg_contamination": float(sub["t1_fg_contamination"].mean()),
                    "failure_rate": float(sub["t1_failure"].mean()),
                    "delta_miou_vs_d0": float(sub["t1_delta_iou"].mean()),
                    "delta_boundary_iou_vs_d0": float(sub["t1_delta_boundary_iou"].mean()),
                    "delta_fg_loss_vs_d0": float(sub["t1_delta_fg_loss"].mean()),
                    "delta_fg_contam_vs_d0": float(sub["t1_delta_fg_contamination"].mean()),
                    "fg_area_increase_pct_mean": float(sub["fg_area_increase_pct"].mean()),
                    "fg_area_increase_pct_median": float(sub["fg_area_increase_pct"].median()),
                    "ring_fg_px_total": fg_tot,
                    "ring_bg_px_total": bg_tot,
                    "ring_fg_precision_micro_pct": (100.0 * fg_tot / ring_tot) if ring_tot > 0 else np.nan,
                    "ring_fg_precision_macro_pct": float(sub["t1_ring_fg_precision_pct"].mean()) if sub["t1_ring_fg_precision_pct"].notna().any() else np.nan,
                }
            )

    tier2_slices = [
        ("tier2_unclipped", "size_small_lt4096", lambda d: d["t2_size_bin"] == "small"),
        ("tier2_unclipped", "size_medium_4k_32k", lambda d: d["t2_size_bin"] == "medium"),
        ("tier2_unclipped", "size_large_ge32k", lambda d: d["t2_size_bin"] == "large"),
        ("tier2_unclipped", "size_very_small_lt1024", lambda d: d["t2_gt_box_px"] < 1024),
        ("tier2_unclipped", "thin_structure", lambda d: d["diff_thin_structure"] == 1),
    ]
    for tier_name, slice_name, pred_fn in tier2_slices:
        for var_name, _ in VARIANTS:
            sub = t2_all[(t2_all["variant"] == var_name) & pred_fn(t2_all)]
            ring_tot = int(sub["t2_ring_valid_px"].sum())
            fg_tot = int(sub["t2_ring_fg_recovered_px"].sum())
            bg_tot = int(sub["t2_ring_bg_introduced_px"].sum())
            size_rows.append(
                {
                    "eval_tier": tier_name,
                    "stratum": slice_name,
                    "variant": var_name,
                    "n_instances": len(sub),
                    "n_images": int(sub["image_id"].nunique()),
                    "miou": float(sub["t2_unclipped_iou"].mean()),
                    "dice": float(sub["t2_unclipped_dice"].mean()),
                    "boundary_iou": float(sub["t2_unclipped_boundary_iou"].mean()),
                    "boundary_f1": float(sub["t2_unclipped_boundary_f1"].mean()),
                    "precision": float(sub["t2_unclipped_precision"].mean()),
                    "recall": float(sub["t2_unclipped_recall"].mean()),
                    "fg_loss": float(sub["t2_unclipped_fg_loss"].mean()),
                    "bg_leakage": float(sub["t2_unclipped_bg_leakage"].mean()),
                    "fg_contamination": float(sub["t2_unclipped_fg_contamination"].mean()),
                    "failure_rate": float(sub["t2_unclipped_failure"].mean()),
                    "delta_miou_vs_d0": float(sub["t2_delta_unclipped_iou"].mean()),
                    "delta_boundary_iou_vs_d0": float(sub["t2_delta_unclipped_boundary_iou"].mean()),
                    "delta_fg_loss_vs_d0": float(sub["t2_delta_unclipped_fg_loss"].mean()),
                    "delta_fg_contam_vs_d0": float(sub["t2_delta_unclipped_fg_contamination"].mean()),
                    "fg_area_increase_pct_mean": float(sub["fg_area_increase_pct"].mean()),
                    "fg_area_increase_pct_median": float(sub["fg_area_increase_pct"].median()),
                    "ring_fg_px_total": fg_tot,
                    "ring_bg_px_total": bg_tot,
                    "ring_fg_precision_micro_pct": (100.0 * fg_tot / ring_tot) if ring_tot > 0 else np.nan,
                    "ring_fg_precision_macro_pct": float(sub["t2_ring_fg_precision_pct"].mean()) if sub["t2_ring_fg_precision_pct"].notna().any() else np.nan,
                }
            )

    pd.DataFrame(size_rows).to_csv(ROOT_DIR / "DILATION_SIZE_ANALYSIS.csv", index=False)

    # Source-Image-Clustered Paired Bootstrap CIs (BOUNDARY_PAIRED_BOOTSTRAP_CIS.csv)
    boot_rows = []
    t1_pivs = {}
    t1_metrics = [
        "t1_iou", "t1_dice", "t1_boundary_iou", "t1_boundary_f1",
        "t1_precision", "t1_recall", "t1_fg_loss", "t1_bg_leakage",
        "t1_fg_contamination", "t1_failure",
    ]
    t1_base_meta = t1_all[t1_all["variant"] == "D0"].set_index("instance_id")
    t1_order = t1_base_meta.index.tolist()
    for m in t1_metrics:
        t1_pivs[m] = t1_all.pivot(index="instance_id", columns="variant", values=m).loc[t1_order]

    t1_boot_slices = [
        ("tier1_all", np.ones(len(t1_order), dtype=bool)),
        ("tier1_small", (t1_base_meta["t1_size_bin"] == "small").to_numpy()),
        ("tier1_medium", (t1_base_meta["t1_size_bin"] == "medium").to_numpy()),
        ("tier1_large", (t1_base_meta["t1_size_bin"] == "large").to_numpy()),
        ("tier1_thin", (t1_base_meta["diff_thin_structure"] == 1).to_numpy()),
        ("tier1_single_clean", (t1_base_meta["tier1_stratum"] == "single_clean").to_numpy()),
        ("tier1_multi_disjoint", (t1_base_meta["tier1_stratum"] == "multi_disjoint").to_numpy()),
        ("tier1_multi_overlap_split", (t1_base_meta["tier1_stratum"] == "multi_overlap_split").to_numpy()),
    ]
    t1_clusters = t1_base_meta["image_id"].to_numpy()
    t1_pairs = [("D1", "D0"), ("D2", "D0"), ("D3", "D0"), ("D5", "D0"), ("D_adapt", "D0"), ("D2", "D1"), ("D3", "D2"), ("D_adapt", "D1")]

    for sl_name, sl_mask in t1_boot_slices:
        m_list = t1_metrics if sl_name == "tier1_all" else ["t1_iou", "t1_boundary_iou", "t1_boundary_f1", "t1_fg_loss", "t1_fg_contamination"]
        for va, vb in t1_pairs:
            if sl_name != "tier1_all" and vb != "D0":
                continue
            for met in m_list:
                a = t1_pivs[met][va].to_numpy(dtype=np.float64)[sl_mask]
                b = t1_pivs[met][vb].to_numpy(dtype=np.float64)[sl_mask]
                res = clustered_paired_bootstrap_ci(a, b, t1_clusters[sl_mask], n_boot=2000, seed=42)
                boot_rows.append({"eval_slice": sl_name, "variant_a": va, "variant_b": vb, "metric": met, **res})

    # Tier-2 Valid Clustered Bootstrap CIs (G = 996 image clusters)
    t2_base_meta = t2_all[t2_all["variant"] == "D0"].set_index("instance_id")
    t2_order = t2_base_meta.index.tolist()
    t2_clusters = t2_base_meta["image_id"].to_numpy()
    t2_metrics = [
        "t2_unclipped_iou", "t2_unclipped_boundary_iou", "t2_unclipped_boundary_f1",
        "t2_unclipped_fg_loss", "t2_unclipped_fg_contamination", "t2_box_iou",
        "t2_box_boundary_iou", "t2_box_fg_loss", "t2_box_fg_contamination",
    ]
    t2_pivs = {
        m: t2_all.pivot(index="instance_id", columns="variant", values=m).loc[t2_order]
        for m in t2_metrics
    }
    for va, vb in [("D1", "D0"), ("D2", "D0"), ("D3", "D0"), ("D5", "D0"), ("D_adapt", "D0"), ("D2", "D1")]:
        for met in t2_metrics:
            a = t2_pivs[met][va].to_numpy(dtype=np.float64)
            b = t2_pivs[met][vb].to_numpy(dtype=np.float64)
            res = clustered_paired_bootstrap_ci(a, b, t2_clusters, n_boot=2000, seed=42)
            boot_rows.append({"eval_slice": "tier2_valid_all", "variant_a": va, "variant_b": vb, "metric": met, **res})

    # Tier-2 Single-Target Full-GT (N=420)
    t2sf_base = t2_sf_all[t2_sf_all["variant"] == "D0"].set_index("instance_id")
    t2sf_order = t2sf_base.index.tolist()
    t2sf_clusters = t2sf_base["image_id"].to_numpy()
    t2sf_metrics = [
        "t2_single_full_iou", "t2_single_full_boundary_iou", "t2_single_full_boundary_f1",
        "t2_single_full_fg_loss", "t2_single_full_fg_contamination",
    ]
    t2sf_pivs = {
        m: t2_sf_all.pivot(index="instance_id", columns="variant", values=m).loc[t2sf_order]
        for m in t2sf_metrics
    }
    for va, vb in [("D1", "D0"), ("D2", "D0"), ("D3", "D0"), ("D5", "D0"), ("D_adapt", "D0"), ("D2", "D1")]:
        for met in t2sf_metrics:
            a = t2sf_pivs[met][va].to_numpy(dtype=np.float64)
            b = t2sf_pivs[met][vb].to_numpy(dtype=np.float64)
            res = clustered_paired_bootstrap_ci(a, b, t2sf_clusters, n_boot=2000, seed=42)
            boot_rows.append({"eval_slice": "tier2_single_full_gt", "variant_a": va, "variant_b": vb, "metric": met, **res})

    pd.DataFrame(boot_rows).to_csv(ROOT_DIR / "BOUNDARY_PAIRED_BOOTSTRAP_CIS.csv", index=False)
    print(f"[Exp A] Completed cleanly in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
