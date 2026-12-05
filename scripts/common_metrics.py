"""Quantitative segmentation evaluation metrics and paired bootstrap inference."""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def decode_imagenets_mask(mask_rgb: np.ndarray) -> np.ndarray:
    """Decode ImageNet-S RGB PNG mask into 2D integer semantic IDs."""
    return mask_rgb[:, :, 1].astype(np.int32) * 256 + mask_rgb[:, :, 0].astype(np.int32)


def mask_to_boundary(mask: np.ndarray, dilation_ratio: float = 0.02) -> np.ndarray:
    """
    Extract boundary band following Cheng et al. (CVPR 2021) Boundary IoU:
    https://github.com/bowenc0221/boundary-iou-api
    """
    h, w = mask.shape
    mask_u8 = (mask.astype(np.uint8) > 0).astype(np.uint8)
    if mask_u8.sum() == 0:
        return np.zeros((h, w), dtype=bool)
    img_diag = np.sqrt(h * h + w * w)
    dilation = max(1, int(round(dilation_ratio * img_diag)))
    padded = cv2.copyMakeBorder(mask_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(padded, kernel, iterations=dilation)[1 : h + 1, 1 : w + 1]
    return (mask_u8 - eroded) > 0


def mask_to_contour(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel inner object contour for Boundary F1 computation."""
    h, w = mask.shape
    mask_u8 = (mask.astype(np.uint8) > 0).astype(np.uint8)
    if mask_u8.sum() == 0:
        return np.zeros((h, w), dtype=bool)
    padded = cv2.copyMakeBorder(mask_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(padded, kernel, iterations=1)[1 : h + 1, 1 : w + 1]
    return (mask_u8 - eroded) > 0


def compute_boundary_f1(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    tau_ratio: float = 0.008,
) -> float:
    """
    Compute Boundary F1 (BF-score) within normalized distance tolerance tau.
    """
    h, w = gt_mask.shape
    tau = max(1.0, round(tau_ratio * np.sqrt(h * h + w * w)))

    gt_c = mask_to_contour(gt_mask)
    pred_c = mask_to_contour(pred_mask)
    if valid_mask is not None:
        gt_c = gt_c & valid_mask
        pred_c = pred_c & valid_mask

    n_gt = int(gt_c.sum())
    n_pred = int(pred_c.sum())
    if n_gt == 0 and n_pred == 0:
        return 1.0
    if n_gt == 0 or n_pred == 0:
        return 0.0

    # Distance from each pixel to nearest contour pixel
    dist_to_gt = cv2.distanceTransform((~gt_c).astype(np.uint8), cv2.DIST_L2, 3)
    dist_to_pred = cv2.distanceTransform((~pred_c).astype(np.uint8), cv2.DIST_L2, 3)

    b_prec = float((dist_to_gt[pred_c] <= tau).sum()) / float(n_pred)
    b_rec = float((dist_to_pred[gt_c] <= tau).sum()) / float(n_gt)
    if b_prec + b_rec == 0.0:
        return 0.0
    return 2.0 * b_prec * b_rec / (b_prec + b_rec)


def compute_image_metrics(
    pred_mask: np.ndarray,
    gt_raw_id_mask: np.ndarray,
    target_cid: int,
    ignore_id: int = 1000,
    boundary_dilation_ratio: float = 0.02,
    boundary_f1_tau_ratio: float = 0.008,
    failure_iou_threshold: float = 0.50,
    had_error: bool = False,
) -> Dict[str, float]:
    """
    Compute all per-image foreground segmentation metrics on valid (non-ignore) pixels.
    """
    pred = pred_mask.astype(bool)
    valid = gt_raw_id_mask != ignore_id
    gt = gt_raw_id_mask == target_cid

    pred_v = pred[valid]
    gt_v = gt[valid]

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
    bg_fdr = 1.0 - precision if (tp + fp) > 0 else 1.0

    # Boundary IoU (Cheng et al. CVPR 2021) evaluated over valid pixels
    b_gt = mask_to_boundary(gt, dilation_ratio=boundary_dilation_ratio) & valid
    b_pred = mask_to_boundary(pred, dilation_ratio=boundary_dilation_ratio) & valid
    b_inter = int(np.logical_and(b_gt, b_pred).sum())
    b_union = int(np.logical_or(b_gt, b_pred).sum())
    boundary_iou = float(b_inter / b_union) if b_union > 0 else 0.0

    # Boundary F1
    boundary_f1 = compute_boundary_f1(
        pred, gt, valid_mask=valid, tau_ratio=boundary_f1_tau_ratio
    )

    pred_area = int(pred.sum())
    total_area = int(pred.size)
    is_empty_or_degenerate = (pred_area == 0) or (pred_area == total_area) or had_error
    is_failure = is_empty_or_degenerate or (iou < failure_iou_threshold)

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "boundary_iou": boundary_iou,
        "boundary_f1": boundary_f1,
        "fg_loss": fg_loss,
        "bg_leakage": bg_leakage,
        "bg_fdr": bg_fdr,
        "tp_pixels": tp,
        "fp_pixels": fp,
        "fn_pixels": fn,
        "tn_pixels": tn,
        "pred_area_pixels": pred_area,
        "gt_area_pixels": tp + fn,
        "empty_or_error": int(is_empty_or_degenerate),
        "failure": int(is_failure),
    }


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float, float]:
    """
    Compute paired bootstrap mean difference (a - b), 95% CI, and two-sided bootstrap p-value.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    obs_diff = float(np.mean(diff))
    rng = np.random.default_rng(seed)

    # Vectorized chunked bootstrap to keep memory tiny
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 200
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diff[idx].mean(axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    p_le = float(np.mean(boot_means <= 0.0))
    p_ge = float(np.mean(boot_means >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return obs_diff, lo, hi, p_val
