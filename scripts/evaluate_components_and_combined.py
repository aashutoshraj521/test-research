"""Experiment C (Part 2), Strategy Comparison (C0-C3), and Combined Component + Boundary Evaluation."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import optimize, stats
from scipy.ndimage import maximum_filter, minimum_filter

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from common_metrics import decode_imagenets_mask
from run_boundary_experiment import (
    VARIANTS,
    adaptive_radius_rule,
    clustered_paired_bootstrap_ci,
    dilate_exact_edt,
    precompute_gt_boundary_cache,
    score_mask_against_cache,
)


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    y_pred_pos: np.ndarray,
    areas_px: np.ndarray,
) -> Dict[str, float]:
    """Compute Precision, Recall, F1, FAR, FRR, genuine FG px lost, unwanted px removed."""
    tp = int(np.logical_and(y_true == 1, y_pred_pos == 1).sum())
    fp = int(np.logical_and(y_true == 0, y_pred_pos == 1).sum())
    fn = int(np.logical_and(y_true == 1, y_pred_pos == 0).sum())
    tn = int(np.logical_and(y_true == 0, y_pred_pos == 0).sum())

    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    far = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0  # False acceptance rate
    frr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0  # False rejection rate

    fg_px_lost = int(areas_px[(y_true == 1) & (y_pred_pos == 0)].sum())
    fg_px_kept = int(areas_px[(y_true == 1) & (y_pred_pos == 1)].sum())
    bg_px_removed = int(areas_px[(y_true == 0) & (y_pred_pos == 0)].sum())
    bg_px_kept = int(areas_px[(y_true == 0) & (y_pred_pos == 1)].sum())

    tot_fg_px = fg_px_lost + fg_px_kept
    tot_bg_px = bg_px_removed + bg_px_kept

    return {
        "n_total": int(len(y_true)),
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "far": far,
        "frr": frr,
        "specificity": 1.0 - far,
        "balanced_acc": 0.5 * (rec + (1.0 - far)),
        "youden_j": rec - far,
        "fg_px_discarded": fg_px_lost,
        "fg_px_retained": fg_px_kept,
        "fg_px_recall": float(fg_px_kept / tot_fg_px) if tot_fg_px > 0 else np.nan,
        "unwanted_px_removed": bg_px_removed,
        "unwanted_px_retained": bg_px_kept,
        "unwanted_px_removal_rate": float(bg_px_removed / tot_bg_px) if tot_bg_px > 0 else np.nan,
    }


def compute_auroc_and_auprc(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Compute exact AUROC (Mann-Whitney U) and Average Precision (AUPRC) without sklearn."""
    ok = np.isfinite(y_true) & np.isfinite(scores)
    y = y_true[ok].astype(int)
    s = scores[ok].astype(np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan, np.nan
    ranks = stats.rankdata(s)
    u = float(ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0
    auroc = float(u / (n_pos * n_neg))

    # Exact step-function Average Precision over descending sorted unique thresholds
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp_cum = np.cumsum(y_ord)
    k_idx = np.arange(1, len(y_ord) + 1)
    prec_k = tp_cum / k_idx
    auprc = float(prec_k[y_ord == 1].sum() / n_pos)
    return auroc, auprc


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, reg: float = 1.0) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit standardized L2-regularized logistic regression strictly on calibration set."""
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    Xs = (X - mu) / sd
    n, d = Xs.shape

    def loss_and_grad(params):
        w = params[:d]
        b = params[d]
        logits = np.clip(Xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        nll = -np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        loss = nll + 0.5 * (reg / n) * float(np.sum(w * w))
        err = (p - y) / n
        gw = Xs.T @ err + (reg / n) * w
        gb = float(np.sum(err))
        return loss, np.concatenate([gw, [gb]])

    res = optimize.minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="BFGS")
    w = res.x[:d]
    b = float(res.x[d])
    return w, b, mu, sd


def predict_logistic_prob(X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xs = (X - mu) / sd
    logits = np.clip(Xs @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def build_geom_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Construct pure non-GT geometric + similarity features for C3."""
    excl_nb_ratio = df["exclusive_neighbor_box_overlap_px"].to_numpy(dtype=np.float64) / np.maximum(
        1.0, df["component_area_px"].to_numpy(dtype=np.float64)
    )
    return np.column_stack(
        [
            df["dinov2_cos_sim_masked"].to_numpy(dtype=np.float64),
            df["overlap_with_target_box_ratio"].to_numpy(dtype=np.float64),
            excl_nb_ratio,
            np.log1p(df["distance_from_ref_px"].to_numpy(dtype=np.float64)),
            df["normalized_distance_to_ref"].to_numpy(dtype=np.float64),
            np.log1p(df["component_area_px"].to_numpy(dtype=np.float64)),
        ]
    )


def count_background_holes(mask: np.ndarray) -> int:
    """Count enclosed background holes inside binary foreground mask (4-connected background components minus exterior)."""
    if not mask.any():
        return 0
    ys, xs = np.where(mask)
    sub = mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    padded = np.pad((~sub).astype(np.uint8), pad_width=1, mode="constant", constant_values=1)
    nc, _ = cv2.connectedComponents(padded, connectivity=4)
    return max(0, int(nc) - 2)


def main():
    t0 = time.perf_counter()
    base_dir = ROOT_DIR / "outputs" / "instance_eval"
    comp_df = pd.read_csv(base_dir / "COMPONENT_METADATA_SCORED.csv")
    ref_df = pd.read_csv(ROOT_DIR / "COMPONENT_REFERENCE_ANNOTATIONS.csv")
    inst_df = pd.read_csv(base_dir / "INSTANCE_MANIFEST.csv")
    t1_ver = pd.read_csv(base_dir / "TIER1_VERIFIED.csv").set_index("instance_id")
    run_hq = pd.read_csv(base_dir / "hq_sam2_instance_run.csv").set_index("instance_id")
    pir = pd.read_csv(ROOT_DIR / "PER_INSTANCE_RESULTS.csv")
    hq_pir = pir[pir["model_tag"] == "hq_sam2"].set_index("instance_id")

    # Merge manual reference annotations into component table
    ref_cols = [
        "component_id", "eval_split", "manual_label", "is_genuine_target_part", "difficult_tags",
        "case_diff_appearance_same_obj", "case_similar_appearance_diff_obj",
        "case_occluded_target", "case_small_insufficient_info", "case_overlapping_neighbor_box", "qa_note",
    ]
    comp_df = comp_df.merge(ref_df[ref_cols], on="component_id", how="left")

    # =========================================================================
    # 1. EXPERIMENT C: Calibration & Held-Out Evaluation
    # =========================================================================
    ref_sub = comp_df[comp_df["manual_label"].notna()].copy()
    cal_unamb = ref_sub[(ref_sub["eval_split"] == "calibration") & (ref_sub["is_genuine_target_part"].notna())].copy()
    ev_unamb = ref_sub[(ref_sub["eval_split"] == "held_out_eval") & (ref_sub["is_genuine_target_part"].notna())].copy()
    ev_all_amb_neg = ref_sub[ref_sub["eval_split"] == "held_out_eval"].copy()
    ev_all_amb_neg["y_cons"] = ev_all_amb_neg["is_genuine_target_part"].fillna(0.0)

    # Fit C3 (Similarity + Geometric L2 Logistic Model) strictly on calibration unambiguous
    X_cal = build_geom_feature_matrix(cal_unamb)
    y_cal = cal_unamb["is_genuine_target_part"].to_numpy(dtype=np.float64)
    w_c3, b_c3, mu_c3, sd_c3 = fit_logistic_l2(X_cal, y_cal, reg=1.0)

    # Compute C3 score across ALL components
    X_all = build_geom_feature_matrix(comp_df)
    comp_df["c3_combined_score"] = predict_logistic_prob(X_all, w_c3, b_c3, mu_c3, sd_c3)
    ref_sub["c3_combined_score"] = comp_df.loc[ref_sub.index, "c3_combined_score"]
    cal_unamb["c3_combined_score"] = comp_df.loc[cal_unamb.index, "c3_combined_score"]
    ev_unamb["c3_combined_score"] = comp_df.loc[ev_unamb.index, "c3_combined_score"]
    ev_all_amb_neg["c3_combined_score"] = comp_df.loc[ev_all_amb_neg.index, "c3_combined_score"]

    # Threshold sweeps across full observed score range [-0.10, 1.00] (incl. negative CLS similarities)
    thresh_rows = []
    grid_vals = np.round(np.linspace(-0.10, 1.00, 56), 3)

    for split_name, sub_df in [("calibration", cal_unamb), ("held_out_eval", ev_unamb)]:
        y_t = sub_df["is_genuine_target_part"].to_numpy(dtype=int)
        areas = sub_df["component_area_px"].to_numpy(dtype=np.int64)
        for score_method, s_col in [
            ("dinov2_cos_sim_masked", "dinov2_cos_sim_masked"),
            ("dinov2_cos_sim_cls", "dinov2_cos_sim_cls"),
            ("c3_sim_plus_geom_score", "c3_combined_score"),
        ]:
            scores = sub_df[s_col].to_numpy(dtype=np.float64)
            auroc, auprc = compute_auroc_and_auprc(y_t, scores)
            for thr in grid_vals:
                m = compute_binary_classification_metrics(y_t, (scores >= thr).astype(int), areas)
                thresh_rows.append(
                    {
                        "eval_split": split_name,
                        "method": score_method,
                        "threshold": float(thr),
                        "auroc": auroc,
                        "auprc": auprc,
                        **m,
                    }
                )

    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv(ROOT_DIR / "SIMILARITY_THRESHOLD_ANALYSIS.csv", index=False)

    # Select optimal similarity threshold strictly on calibration (maximizing F1, tie-broken by balanced_acc)
    cal_sim = thresh_df[(thresh_df["eval_split"] == "calibration") & (thresh_df["method"] == "dinov2_cos_sim_masked")]
    best_sim_row = cal_sim.sort_values(["f1", "balanced_acc", "threshold"], ascending=[False, False, False]).iloc[0]
    tau_sim = float(best_sim_row["threshold"])

    cal_c3 = thresh_df[(thresh_df["eval_split"] == "calibration") & (thresh_df["method"] == "c3_sim_plus_geom_score")]
    best_c3_row = cal_c3.sort_values(["f1", "balanced_acc", "threshold"], ascending=[False, False, False]).iloc[0]
    tau_c3 = float(best_c3_row["threshold"])

    print(f"[Exp C Calibration] Selected tau_sim={tau_sim:.3f} (Cal F1={best_sim_row['f1']:.4f}, AUROC={best_sim_row['auroc']:.4f})", flush=True)
    print(f"[Exp C Calibration] Selected tau_c3={tau_c3:.3f} (Cal F1={best_c3_row['f1']:.4f}, AUROC={best_c3_row['auroc']:.4f})", flush=True)
    print(f"[Exp C C3 Weights] {dict(zip(['cos_sim','box_ov','excl_peer','log_dist','norm_dist','log_area'], np.round(w_c3, 4)))} | bias={b_c3:.4f}", flush=True)

    # Detailed COMPONENT_SIMILARITY_ANALYSIS.csv across splits, difficult cases, sizes, and label contrasts
    sim_analysis_rows = []
    subsets_for_analysis = [
        ("calibration_unambiguous", cal_unamb),
        ("held_out_eval_unambiguous", ev_unamb),
        ("all_ref_unambiguous", ref_sub[ref_sub["is_genuine_target_part"].notna()]),
        ("held_out_eval_ambig_as_neg", ev_all_amb_neg),
        ("all_ref_diff_appearance_same_obj", ref_sub[(ref_sub["is_genuine_target_part"].notna()) & (ref_sub["case_diff_appearance_same_obj"] == 1)]),
        ("all_ref_similar_appearance_diff_obj", ref_sub[(ref_sub["is_genuine_target_part"].notna()) & (ref_sub["case_similar_appearance_diff_obj"] == 1)]),
        ("all_ref_occluded_target", ref_sub[(ref_sub["is_genuine_target_part"].notna()) & (ref_sub["case_occluded_target"] == 1)]),
        ("all_ref_small_insufficient_info", ref_sub[(ref_sub["is_genuine_target_part"].notna()) & (ref_sub["case_small_insufficient_info"] == 1)]),
        ("all_ref_overlapping_neighbor_box", ref_sub[(ref_sub["is_genuine_target_part"].notna()) & (ref_sub["case_overlapping_neighbor_box"] == 1)]),
        ("all_ref_area_lt25px", ref_sub[(ref_sub["is_genuine_target_part"].notna()) & (ref_sub["component_area_px"] < 25)]),
        ("all_ref_area_25_99px", ref_sub[(ref_sub["is_genuine_target_part"].notna()) & (ref_sub["component_area_px"].between(25, 99))]),
        ("all_ref_area_ge100px", ref_sub[(ref_sub["is_genuine_target_part"].notna()) & (ref_sub["component_area_px"] >= 100)]),
        ("all_ref_genuine_vs_unwanted_bg", ref_sub[ref_sub["manual_label"].isin(["genuine_target_part", "unwanted_background"])]),
        ("all_ref_genuine_vs_other_object", ref_sub[ref_sub["manual_label"].isin(["genuine_target_part", "other_object"])]),
        ("tier1_all_sec_components_ge25", comp_df[(comp_df["is_reference"] == 0) & (comp_df["is_tier1_verified"] == 1) & (comp_df["component_area_px"] >= 25)]),
        ("tier1_all_sec_components_all_sizes", comp_df[(comp_df["is_reference"] == 0) & (comp_df["is_tier1_verified"] == 1)]),
    ]
    for s_name, sdf in subsets_for_analysis:
        if len(sdf) < 5:
            continue
        if "y_cons" in sdf.columns and s_name == "held_out_eval_ambig_as_neg":
            y_v = sdf["y_cons"].to_numpy(dtype=int)
        elif s_name.startswith("tier1_"):
            y_v = (sdf["t1_gt_overlap_ratio"] >= 0.50).astype(int).to_numpy()
        else:
            y_v = sdf["is_genuine_target_part"].to_numpy(dtype=int)

        areas = sdf["component_area_px"].to_numpy(dtype=np.int64)
        for m_name, s_col, thr in [
            ("dinov2_sim_only_C2", "dinov2_cos_sim_masked", tau_sim),
            ("dinov2_cls_ablation", "dinov2_cos_sim_cls", tau_sim),
            ("dinov2_sim_plus_geom_C3", "c3_combined_score", tau_c3),
        ]:
            sc = sdf[s_col].to_numpy(dtype=np.float64)
            auroc, auprc = compute_auroc_and_auprc(y_v, sc)
            m = compute_binary_classification_metrics(y_v, (sc >= thr).astype(int), areas)
            pos_sc = sc[y_v == 1]
            neg_sc = sc[y_v == 0]
            sim_analysis_rows.append(
                {
                    "subset": s_name,
                    "method": m_name,
                    "threshold_applied": thr,
                    "auroc": auroc,
                    "auprc": auprc,
                    "mean_score_pos": float(pos_sc.mean()) if len(pos_sc) else np.nan,
                    "std_score_pos": float(pos_sc.std()) if len(pos_sc) > 1 else np.nan,
                    "mean_score_neg": float(neg_sc.mean()) if len(neg_sc) else np.nan,
                    "std_score_neg": float(neg_sc.std()) if len(neg_sc) > 1 else np.nan,
                    **m,
                }
            )
    pd.DataFrame(sim_analysis_rows).to_csv(ROOT_DIR / "COMPONENT_SIMILARITY_ANALYSIS.csv", index=False)

    # =========================================================================
    # 2. Apply C0..C3 Decisions Across All 11,366 Components -> PER_COMPONENT_RESULTS.csv
    # =========================================================================
    is_ref = comp_df["is_reference"].to_numpy() == 1
    sim_vals = comp_df["dinov2_cos_sim_masked"].to_numpy()
    c3_vals = comp_df["c3_combined_score"].to_numpy()

    comp_df["c0_accepted"] = 1
    comp_df["c1_accepted"] = is_ref.astype(int)
    comp_df["c2_accepted"] = np.where(is_ref | (sim_vals >= tau_sim), 1, 0)
    comp_df["c3_accepted"] = np.where(is_ref | (c3_vals >= tau_c3), 1, 0)
    comp_df["c2_threshold_used"] = tau_sim
    comp_df["c3_threshold_used"] = tau_c3

    c2_reasons = []
    c3_reasons = []
    for i in range(len(comp_df)):
        if is_ref[i]:
            c2_reasons.append("ACCEPTED_REFERENCE_C1")
            c3_reasons.append("ACCEPTED_REFERENCE_C1")
        else:
            c2_reasons.append("ACCEPTED_SIMILARITY" if comp_df.loc[i, "c2_accepted"] == 1 else f"REJECTED_LOW_SIMILARITY (<{tau_sim:.3f})")
            c3_reasons.append("ACCEPTED_SIM_GEOM" if comp_df.loc[i, "c3_accepted"] == 1 else f"REJECTED_SIM_GEOM (<{tau_c3:.3f})")
    comp_df["c2_decision_reason"] = c2_reasons
    comp_df["c3_decision_reason"] = c3_reasons

    comp_df.to_csv(ROOT_DIR / "PER_COMPONENT_RESULTS.csv", index=False)

    # Log Component Filtering Failures (on manually annotated subset + remaining Tier-1 >=25px)
    fail_rows = []
    seen_fail_cids = set()
    for _, r in comp_df[comp_df["manual_label"].isin(["genuine_target_part", "unwanted_background", "other_object"])].iterrows():
        y_gt = int(r["is_genuine_target_part"])
        if int(r["c2_accepted"]) != y_gt or int(r["c3_accepted"]) != y_gt:
            seen_fail_cids.add(str(r["component_id"]))
            ftype = "FALSE_REJECTION_GENUINE_PART" if y_gt == 1 else (
                "FALSE_ACCEPTANCE_OTHER_OBJECT" if r["manual_label"] == "other_object" else "FALSE_ACCEPTANCE_BACKGROUND"
            )
            fail_rows.append(
                {
                    "source": f"manual_ref_{r['eval_split']}",
                    "component_id": r["component_id"],
                    "instance_id": r["instance_id"],
                    "image_id": r["image_id"],
                    "class_name": r["class_name"],
                    "component_area_px": int(r["component_area_px"]),
                    "distance_from_ref_px": float(r["distance_from_ref_px"]),
                    "overlap_with_target_box_ratio": float(r["overlap_with_target_box_ratio"]),
                    "overlap_with_neighbor_box_ratio": float(r["overlap_with_neighbor_box_ratio"]),
                    "manual_label": r["manual_label"],
                    "difficult_tags": r["difficult_tags"],
                    "dinov2_cos_sim_masked": float(r["dinov2_cos_sim_masked"]),
                    "c3_combined_score": float(r["c3_combined_score"]),
                    "c2_accepted": int(r["c2_accepted"]),
                    "c3_accepted": int(r["c3_accepted"]),
                    "failure_type": ftype,
                    "qa_note": r["qa_note"],
                }
            )
    t1_extra_ge25 = comp_df[
        (comp_df["is_reference"] == 0)
        & (comp_df["is_tier1_verified"] == 1)
        & (comp_df["component_area_px"] >= 25)
        & (~comp_df["component_id"].isin(seen_fail_cids))
    ]
    for _, r in t1_extra_ge25.iterrows():
        if pd.notna(r["manual_label"]):
            continue
        ov = float(r["t1_gt_overlap_ratio"])
        y_gt = int(ov >= 0.50)
        if int(r["c2_accepted"]) != y_gt or int(r["c3_accepted"]) != y_gt:
            ftype = "FALSE_REJECTION_GENUINE_PART" if y_gt == 1 else "FALSE_ACCEPTANCE_BACKGROUND"
            fail_rows.append(
                {
                    "source": "tier1_gt_ge25px",
                    "component_id": r["component_id"],
                    "instance_id": r["instance_id"],
                    "image_id": r["image_id"],
                    "class_name": r["class_name"],
                    "component_area_px": int(r["component_area_px"]),
                    "distance_from_ref_px": float(r["distance_from_ref_px"]),
                    "overlap_with_target_box_ratio": float(r["overlap_with_target_box_ratio"]),
                    "overlap_with_neighbor_box_ratio": float(r["overlap_with_neighbor_box_ratio"]),
                    "manual_label": "tier1_gt_ge50pct" if y_gt == 1 else "tier1_gt_lt50pct",
                    "difficult_tags": "",
                    "dinov2_cos_sim_masked": float(r["dinov2_cos_sim_masked"]),
                    "c3_combined_score": float(r["c3_combined_score"]),
                    "c2_accepted": int(r["c2_accepted"]),
                    "c3_accepted": int(r["c3_accepted"]),
                    "failure_type": ftype,
                    "qa_note": f"Tier-1 GT overlap={ov:.3f}",
                }
            )
    pd.DataFrame(fail_rows).to_csv(ROOT_DIR / "COMPONENT_FILTERING_FAILURES.csv", index=False)

    # =========================================================================
    # 3. Combined Boundary + Component Strategy Evaluation (C0-C3 x D0-D5, D_adapt)
    # =========================================================================
    comp_by_inst = {iid: grp for iid, grp in comp_df.groupby("instance_id", sort=False)}
    per_inst_dil_c0 = pd.read_csv(ROOT_DIR / "PER_INSTANCE_DILATION_RESULTS.csv")
    c0_lookup = {
        (str(r["instance_id"]), str(r["variant"])): r
        for _, r in per_inst_dil_c0.iterrows()
    }

    strat_d0_records = []
    comb_records = []
    grouped_inst = inst_df.groupby("image_id", sort=False)
    total_imgs = len(grouped_inst)

    strategies = ["C0", "C1", "C2", "C3"]

    for img_idx, (img_id, grp) in enumerate(grouped_inst, start=1):
        r0 = grp.iloc[0]
        h, w = int(r0["height"]), int(r0["width"])
        cid = int(r0["class_id"])
        gt_bgr = cv2.imread(str(r0["mask_path"]), cv2.IMREAD_COLOR)
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        seg_ids = decode_imagenets_mask(gt_rgb)
        valid_mask = seg_ids != 1000
        gt_sem = seg_ids == cid
        other_fg = (seg_ids > 0) & (seg_ids != cid) & valid_mask

        for _, row in grp.iterrows():
            iid = str(row["instance_id"])
            pir_row = hq_pir.loc[iid]
            is_valid_t2 = int(pir_row["is_valid_tier2"])
            has_t1 = iid in t1_ver.index
            has_t2_gt = int(row["gt_sem_in_box_pixels"]) > 0
            is_single = int(row["is_multi_target"]) == 0

            x1, y1, x2, y2 = json.loads(row["bbox_xyxy_json"])
            own_box = np.zeros((h, w), dtype=bool)
            own_box[y1:y2, x1:x2] = True

            m_raw = cv2.imread(str(run_hq.loc[iid, "mask_saved_path"]), cv2.IMREAD_UNCHANGED) > 0
            c_grp = comp_by_inst[iid]
            n_comps_raw = len(c_grp)

            # Build filtered masks C0..C3
            if n_comps_raw <= 1:
                strat_masks = {s: m_raw for s in strategies}
                rejected_masks = {s: np.zeros((h, w), dtype=bool) for s in strategies}
            else:
                _, labels = cv2.connectedComponents(m_raw.astype(np.uint8), connectivity=8)
                strat_masks = {"C0": m_raw}
                rejected_masks = {"C0": np.zeros((h, w), dtype=bool)}
                for s_name, acc_col in [("C1", "c1_accepted"), ("C2", "c2_accepted"), ("C3", "c3_accepted")]:
                    acc_lbls = c_grp.loc[c_grp[acc_col] == 1, "cv_label"].to_numpy(dtype=np.int32)
                    mf = np.isin(labels, acc_lbls)
                    strat_masks[s_name] = mf
                    rejected_masks[s_name] = m_raw & (~mf)

            # Precompute GT caches only if needed for non-C0 masks
            t1_gt = (cv2.imread(str(t1_ver.loc[iid, "gt_mask_path"]), cv2.IMREAD_GRAYSCALE) > 0) if has_t1 else None
            t1_cache = precompute_gt_boundary_cache(t1_gt, valid_mask) if has_t1 else None
            t2_gt_box = (gt_sem & own_box) if has_t2_gt else None
            t2_cache = precompute_gt_boundary_cache(t2_gt_box, valid_mask) if has_t2_gt else None
            t2_s_cache = precompute_gt_boundary_cache(gt_sem, valid_mask) if (has_t2_gt and is_single) else None

            # Cache dilated outputs per unique filtered mask signature to avoid redundant EDT/scoring
            # Note: C1, C2, C3 share mask arrays identically whenever their accepted component sets match C0 or each other!
            mask_eval_cache: Dict[bytes, Dict[str, dict]] = {}

            for s_name in strategies:
                mf = strat_masks[s_name]
                rej = rejected_masks[s_name]
                # Key combines filtered mask hash and rejected mask hash (though rej = m_raw & ~mf uniquely depends on mf)
                m_key = hashlib.blake2b(mf.tobytes(), digest_size=16).digest()
                mf_area = int(mf.sum())
                if n_comps_raw <= 1:
                    n_comps_filt = 1
                    lbl_f = mf.astype(np.int32)
                else:
                    nc_f, lbl_f = cv2.connectedComponents(mf.astype(np.uint8), connectivity=8)
                    n_comps_filt = int(nc_f - 1)
                holes_before = count_background_holes(mf)

                if m_key not in mask_eval_cache:
                    edt_f = dilate_exact_edt(mf, max_r=5)
                    edt_rej = dilate_exact_edt(rej, max_r=3) if rej.any() else None
                    var_out = {}
                    is_identical_to_c0 = (s_name == "C0") or np.array_equal(mf, m_raw)

                    for var_name, r_val in VARIANTS:
                        r_used = adaptive_radius_rule(mf_area) if r_val < 0 else r_val
                        m_naive = mf if r_used == 0 else (edt_f <= float(r_used))
                        rej_reintro_naive = int((m_naive & rej).sum())
                        # Prevent rejected component pixels from being reintroduced by dilation
                        m_exp = m_naive & (~rej)
                        rej_reintro_guarded = int((m_exp & rej).sum())
                        assert rej_reintro_guarded == 0

                        ring = m_exp & (~mf)
                        add_px = int(ring.sum())
                        other_cat_px = int((m_exp & other_fg).sum())

                        # Holes (both removed and newly created by bridging) & artificial component connections
                        holes_after = count_background_holes(m_exp) if r_used > 0 else holes_before
                        holes_removed = max(0, holes_before - holes_after)
                        holes_created = max(0, holes_after - holes_before)
                        n_comps_after = (
                            n_comps_filt
                            if r_used == 0 or n_comps_filt <= 1
                            else int(cv2.connectedComponents(m_exp.astype(np.uint8), connectivity=8)[0] - 1)
                        )
                        connections_formed = max(0, n_comps_filt - n_comps_after)
                        artificially_connected = int((n_comps_filt >= 2) and (n_comps_after < n_comps_filt))

                        # Unnecessary BG between components:
                        # (1) ring pixels within 3px of rejected components;
                        # (2) ring pixels within r_used Chebyshev radius of >=2 distinct retained components
                        bg_near_rej = (
                            int((ring & (edt_rej <= 3.0)).sum())
                            if (edt_rej is not None and ring.any())
                            else 0
                        )
                        bg_bridging_acc = 0
                        if n_comps_filt >= 2 and r_used > 0 and ring.any():
                            ys_b, xs_b = np.where(m_exp)
                            by1, by2 = int(ys_b.min()), int(ys_b.max()) + 1
                            bx1, bx2 = int(xs_b.min()), int(xs_b.max()) + 1
                            lbl_sub = lbl_f[by1:by2, bx1:bx2]
                            ring_sub = ring[by1:by2, bx1:bx2]
                            k_sz = 2 * r_used + 1
                            max_l = maximum_filter(lbl_sub, size=k_sz)
                            pos_l = np.where(lbl_sub > 0, lbl_sub, n_comps_filt + 1)
                            min_l = minimum_filter(pos_l, size=k_sz)
                            bg_bridging_acc = int((ring_sub & (min_l <= n_comps_filt) & (max_l > min_l)).sum())

                        # Reuse C0 metrics directly whenever mf == m_raw and radius matches!
                        c0_row_match = None
                        if is_identical_to_c0:
                            c0_cand = c0_lookup[(iid, var_name)]
                            if int(c0_cand["radius_px"]) == int(r_used):
                                c0_row_match = c0_cand

                        if c0_row_match is not None:
                            mt1 = (
                                {
                                    "iou": float(c0_row_match["t1_iou"]),
                                    "dice": float(c0_row_match["t1_dice"]),
                                    "boundary_iou": float(c0_row_match["t1_boundary_iou"]),
                                    "boundary_f1": float(c0_row_match["t1_boundary_f1"]),
                                    "precision": float(c0_row_match["t1_precision"]),
                                    "recall": float(c0_row_match["t1_recall"]),
                                    "fg_loss": float(c0_row_match["t1_fg_loss"]),
                                    "bg_leakage": float(c0_row_match["t1_bg_leakage"]),
                                    "fg_contamination": float(c0_row_match["t1_fg_contamination"]),
                                    "failure": int(c0_row_match["t1_failure"]),
                                }
                                if has_t1
                                else None
                            )
                            mt2u = (
                                {
                                    "iou": float(c0_row_match["t2_unclipped_iou"]),
                                    "dice": float(c0_row_match["t2_unclipped_dice"]),
                                    "boundary_iou": float(c0_row_match["t2_unclipped_boundary_iou"]),
                                    "boundary_f1": float(c0_row_match["t2_unclipped_boundary_f1"]),
                                    "precision": float(c0_row_match["t2_unclipped_precision"]),
                                    "recall": float(c0_row_match["t2_unclipped_recall"]),
                                    "fg_loss": float(c0_row_match["t2_unclipped_fg_loss"]),
                                    "bg_leakage": float(c0_row_match["t2_unclipped_bg_leakage"]),
                                    "fg_contamination": float(c0_row_match["t2_unclipped_fg_contamination"]),
                                    "failure": int(c0_row_match["t2_unclipped_failure"]),
                                }
                                if has_t2_gt
                                else None
                            )
                            mt2sf = (
                                {
                                    "iou": float(c0_row_match["t2_single_full_iou"]),
                                    "boundary_iou": float(c0_row_match["t2_single_full_boundary_iou"]),
                                    "boundary_f1": float(c0_row_match["t2_single_full_boundary_f1"]),
                                    "fg_loss": float(c0_row_match["t2_single_full_fg_loss"]),
                                    "fg_contamination": float(c0_row_match["t2_single_full_fg_contamination"]),
                                }
                                if (has_t2_gt and is_single)
                                else None
                            )
                        else:
                            mt1 = score_mask_against_cache(m_exp, t1_gt, t1_cache) if has_t1 else None
                            mt2u = score_mask_against_cache(m_exp, t2_gt_box, t2_cache) if has_t2_gt else None
                            mt2sf = score_mask_against_cache(m_exp, gt_sem, t2_s_cache) if (has_t2_gt and is_single) else None

                        ring_val = ring & valid_mask
                        t1_ring_fg = int((ring_val & t1_gt).sum()) if has_t1 else np.nan
                        t1_ring_bg = int((ring_val & (~t1_gt)).sum()) if has_t1 else np.nan
                        t2_ring_fg = int((ring_val & t2_gt_box).sum()) if has_t2_gt else np.nan
                        t2_ring_bg = int((ring_val & (~t2_gt_box)).sum()) if has_t2_gt else np.nan

                        var_out[var_name] = {
                            "radius_px": int(r_used),
                            "expanded_area_px": int(m_exp.sum()),
                            "additional_retained_px": add_px,
                            "other_cat_leak_px": other_cat_px,
                            "rej_naive_reintro_px": rej_reintro_naive,
                            "rej_guarded_reintro_px": rej_reintro_guarded,
                            "bg_near_rej_px": bg_near_rej,
                            "bg_bridging_accepted_px": bg_bridging_acc,
                            "holes_before": holes_before,
                            "holes_after": holes_after,
                            "holes_removed": holes_removed,
                            "holes_created": holes_created,
                            "n_comps_after": n_comps_after,
                            "connections_formed_count": connections_formed,
                            "artificially_connected": artificially_connected,
                            "t1_ring_fg_px": t1_ring_fg,
                            "t1_ring_bg_px": t1_ring_bg,
                            "t2_ring_fg_px": t2_ring_fg,
                            "t2_ring_bg_px": t2_ring_bg,
                            "mt1": mt1,
                            "mt2u": mt2u,
                            "mt2sf": mt2sf,
                        }
                    mask_eval_cache[m_key] = var_out

                cached = mask_eval_cache[m_key]
                for var_name, _ in VARIANTS:
                    vo = cached[var_name]
                    mt1 = vo["mt1"]
                    mt2u = vo["mt2u"]
                    mt2sf = vo["mt2sf"]
                    rec = {
                        "strategy": s_name,
                        "dilation": var_name,
                        "combo": f"{s_name}+{var_name}",
                        "instance_id": iid,
                        "image_id": img_id,
                        "is_multi_component": int(n_comps_raw >= 2),
                        "num_raw_components": n_comps_raw,
                        "num_filtered_components": n_comps_filt,
                        "num_expanded_components": vo["n_comps_after"],
                        "connections_formed_count": vo["connections_formed_count"],
                        "is_tier1_verified": int(has_t1),
                        "is_valid_tier2": is_valid_t2,
                        "is_multi_target": int(row["is_multi_target"]),
                        "filtered_area_px": mf_area,
                        "expanded_area_px": vo["expanded_area_px"],
                        "additional_retained_px": vo["additional_retained_px"],
                        "other_cat_leak_px": vo["other_cat_leak_px"],
                        "rej_naive_reintro_px": vo["rej_naive_reintro_px"],
                        "rej_guarded_reintro_px": vo["rej_guarded_reintro_px"],
                        "bg_near_rej_px": vo["bg_near_rej_px"],
                        "bg_bridging_accepted_px": vo["bg_bridging_accepted_px"],
                        "holes_before": vo["holes_before"],
                        "holes_after": vo["holes_after"],
                        "holes_removed": vo["holes_removed"],
                        "holes_created": vo["holes_created"],
                        "artificially_connected": vo["artificially_connected"],
                        "t1_ring_fg_px": vo["t1_ring_fg_px"],
                        "t1_ring_bg_px": vo["t1_ring_bg_px"],
                        "t2_ring_fg_px": vo["t2_ring_fg_px"],
                        "t2_ring_bg_px": vo["t2_ring_bg_px"],
                        "t1_iou": mt1["iou"] if mt1 else np.nan,
                        "t1_dice": mt1["dice"] if mt1 else np.nan,
                        "t1_boundary_iou": mt1["boundary_iou"] if mt1 else np.nan,
                        "t1_boundary_f1": mt1["boundary_f1"] if mt1 else np.nan,
                        "t1_precision": mt1["precision"] if mt1 else np.nan,
                        "t1_recall": mt1["recall"] if mt1 else np.nan,
                        "t1_fg_loss": mt1["fg_loss"] if mt1 else np.nan,
                        "t1_bg_leakage": mt1["bg_leakage"] if mt1 else np.nan,
                        "t1_fg_contamination": mt1["fg_contamination"] if mt1 else np.nan,
                        "t1_failure": mt1["failure"] if mt1 else np.nan,
                        "t2_unclipped_iou": mt2u["iou"] if mt2u else np.nan,
                        "t2_unclipped_dice": mt2u["dice"] if mt2u else np.nan,
                        "t2_unclipped_boundary_iou": mt2u["boundary_iou"] if mt2u else np.nan,
                        "t2_unclipped_boundary_f1": mt2u["boundary_f1"] if mt2u else np.nan,
                        "t2_unclipped_precision": mt2u["precision"] if mt2u else np.nan,
                        "t2_unclipped_recall": mt2u["recall"] if mt2u else np.nan,
                        "t2_unclipped_fg_loss": mt2u["fg_loss"] if mt2u else np.nan,
                        "t2_unclipped_bg_leakage": mt2u["bg_leakage"] if mt2u else np.nan,
                        "t2_unclipped_fg_contamination": mt2u["fg_contamination"] if mt2u else np.nan,
                        "t2_unclipped_failure": mt2u["failure"] if mt2u else np.nan,
                        "t2_single_full_iou": mt2sf["iou"] if mt2sf else np.nan,
                        "t2_single_full_boundary_iou": mt2sf["boundary_iou"] if mt2sf else np.nan,
                        "t2_single_full_boundary_f1": mt2sf["boundary_f1"] if mt2sf else np.nan,
                        "t2_single_full_fg_loss": mt2sf["fg_loss"] if mt2sf else np.nan,
                        "t2_single_full_fg_contamination": mt2sf["fg_contamination"] if mt2sf else np.nan,
                    }
                    comb_records.append(rec)
                    if var_name == "D0":
                        strat_d0_records.append(rec)

        if img_idx % 200 == 0 or img_idx == total_imgs:
            print(f"[Exp C+Combined] Processed {img_idx}/{total_imgs} images in {time.perf_counter() - t0:.1f}s", flush=True)

    comb_df = pd.DataFrame(comb_records)
    strat_df = pd.DataFrame(strat_d0_records)
    comb_df.to_csv(base_dir / "PER_INSTANCE_COMBINED_RESULTS.csv", index=False)

    # Aggregate COMPONENT_STRATEGY_COMPARISON.csv (D0 undilated across C0..C3)
    strat_comp_rows = []
    slices_strat = [
        ("tier1_all", lambda d: d["is_tier1_verified"] == 1),
        ("tier1_multi_component", lambda d: (d["is_tier1_verified"] == 1) & (d["is_multi_component"] == 1)),
        ("tier2_valid_all", lambda d: d["is_valid_tier2"] == 1),
        ("tier2_valid_multi_component", lambda d: (d["is_valid_tier2"] == 1) & (d["is_multi_component"] == 1)),
        ("tier2_single_full_gt", lambda d: (d["is_valid_tier2"] == 1) & (d["is_multi_target"] == 0)),
    ]
    for sl_name, pred_fn in slices_strat:
        is_t1 = sl_name.startswith("tier1")
        is_sf = sl_name == "tier2_single_full_gt"
        iou_c = "t1_iou" if is_t1 else ("t2_single_full_iou" if is_sf else "t2_unclipped_iou")
        biou_c = "t1_boundary_iou" if is_t1 else ("t2_single_full_boundary_iou" if is_sf else "t2_unclipped_boundary_iou")
        bf1_c = "t1_boundary_f1" if is_t1 else ("t2_single_full_boundary_f1" if is_sf else "t2_unclipped_boundary_f1")
        fgl_c = "t1_fg_loss" if is_t1 else ("t2_single_full_fg_loss" if is_sf else "t2_unclipped_fg_loss")
        fgc_c = "t1_fg_contamination" if is_t1 else ("t2_single_full_fg_contamination" if is_sf else "t2_unclipped_fg_contamination")
        fail_c = "t1_failure" if is_t1 else "t2_unclipped_failure"

        c0_sub = strat_df[pred_fn(strat_df) & (strat_df["strategy"] == "C0")].set_index("instance_id")
        c1_sub = strat_df[pred_fn(strat_df) & (strat_df["strategy"] == "C1")].set_index("instance_id")
        order_ids = c0_sub.index.tolist()
        cl_ids = c0_sub["image_id"].to_numpy()

        for s_name in strategies:
            sub = strat_df[pred_fn(strat_df) & (strat_df["strategy"] == s_name)].set_index("instance_id").loc[order_ids]
            b_vs_c0 = clustered_paired_bootstrap_ci(
                sub[iou_c].to_numpy(), c0_sub[iou_c].to_numpy(), cl_ids, n_boot=2000, seed=42
            )
            b_vs_c1 = clustered_paired_bootstrap_ci(
                sub[iou_c].to_numpy(), c1_sub[iou_c].to_numpy(), cl_ids, n_boot=2000, seed=42
            )
            strat_comp_rows.append(
                {
                    "eval_slice": sl_name,
                    "strategy": s_name,
                    "n_instances": len(sub),
                    "n_images": int(sub["image_id"].nunique()),
                    "miou": float(sub[iou_c].mean()),
                    "boundary_iou": float(sub[biou_c].mean()),
                    "boundary_f1": float(sub[bf1_c].mean()),
                    "fg_loss": float(sub[fgl_c].mean()),
                    "fg_contamination": float(sub[fgc_c].mean()),
                    "failure_rate": float(sub[fail_c].mean()),
                    "total_retained_area_px": int(sub["filtered_area_px"].sum()),
                    "other_cat_leak_px_total": int(sub["other_cat_leak_px"].sum()),
                    "delta_miou_vs_c0": b_vs_c0["diff_a_minus_b"],
                    "ci95_vs_c0_low": b_vs_c0["ci95_low"],
                    "ci95_vs_c0_high": b_vs_c0["ci95_high"],
                    "p_vs_c0": b_vs_c0["p_value_two_sided"],
                    "delta_miou_vs_c1": b_vs_c1["diff_a_minus_b"],
                    "ci95_vs_c1_low": b_vs_c1["ci95_low"],
                    "ci95_vs_c1_high": b_vs_c1["ci95_high"],
                    "p_vs_c1": b_vs_c1["p_value_two_sided"],
                }
            )
    pd.DataFrame(strat_comp_rows).to_csv(ROOT_DIR / "COMPONENT_STRATEGY_COMPARISON.csv", index=False)

    # Aggregate COMBINED_PREPROCESSING_COMPARISON.csv (All 24 combos across Tier-1 & Tier-2)
    comb_rows = []
    for sl_name, pred_fn in [
        ("tier1_all", lambda d: d["is_tier1_verified"] == 1),
        ("tier1_multi_component", lambda d: (d["is_tier1_verified"] == 1) & (d["is_multi_component"] == 1)),
        ("tier2_valid_all", lambda d: d["is_valid_tier2"] == 1),
        ("tier2_single_full_gt", lambda d: (d["is_valid_tier2"] == 1) & (d["is_multi_target"] == 0)),
    ]:
        is_t1 = sl_name.startswith("tier1")
        is_sf = sl_name == "tier2_single_full_gt"
        iou_c = "t1_iou" if is_t1 else ("t2_single_full_iou" if is_sf else "t2_unclipped_iou")
        biou_c = "t1_boundary_iou" if is_t1 else ("t2_single_full_boundary_iou" if is_sf else "t2_unclipped_boundary_iou")
        bf1_c = "t1_boundary_f1" if is_t1 else ("t2_single_full_boundary_f1" if is_sf else "t2_unclipped_boundary_f1")
        fgl_c = "t1_fg_loss" if is_t1 else ("t2_single_full_fg_loss" if is_sf else "t2_unclipped_fg_loss")
        fgc_c = "t1_fg_contamination" if is_t1 else ("t2_single_full_fg_contamination" if is_sf else "t2_unclipped_fg_contamination")
        fail_c = "t1_failure" if is_t1 else "t2_unclipped_failure"

        base_c0d0 = comb_df[pred_fn(comb_df) & (comb_df["combo"] == "C0+D0")].set_index("instance_id")
        order_ids = base_c0d0.index.tolist()
        cl_ids = base_c0d0["image_id"].to_numpy()

        for s_name in strategies:
            for var_name, _ in VARIANTS:
                c_name = f"{s_name}+{var_name}"
                sub = comb_df[pred_fn(comb_df) & (comb_df["combo"] == c_name)].set_index("instance_id").loc[order_ids]
                b_iou = clustered_paired_bootstrap_ci(
                    sub[iou_c].to_numpy(), base_c0d0[iou_c].to_numpy(), cl_ids, n_boot=2000, seed=42
                )
                comb_rows.append(
                    {
                        "eval_slice": sl_name,
                        "combo": c_name,
                        "strategy": s_name,
                        "dilation": var_name,
                        "n_instances": len(sub),
                        "n_images": int(sub["image_id"].nunique()),
                        "miou": float(sub[iou_c].mean()),
                        "boundary_iou": float(sub[biou_c].mean()),
                        "boundary_f1": float(sub[bf1_c].mean()),
                        "fg_loss": float(sub[fgl_c].mean()),
                        "fg_contamination": float(sub[fgc_c].mean()),
                        "failure_rate": float(sub[fail_c].mean()),
                        "delta_miou_vs_c0d0": b_iou["diff_a_minus_b"],
                        "ci95_low": b_iou["ci95_low"],
                        "ci95_high": b_iou["ci95_high"],
                        "p_vs_c0d0": b_iou["p_value_two_sided"],
                        "ring_fg_recovered_px_total": int(sub["t1_ring_fg_px"].sum()) if is_t1 else int(sub["t2_ring_fg_px"].sum()),
                        "ring_bg_introduced_px_total": int(sub["t1_ring_bg_px"].sum()) if is_t1 else int(sub["t2_ring_bg_px"].sum()),
                        "rejected_px_naive_reintro_total": int(sub["rej_naive_reintro_px"].sum()),
                        "rejected_px_guarded_reintro_total": int(sub["rej_guarded_reintro_px"].sum()),
                        "bg_near_rejected_gap_px_total": int(sub["bg_near_rej_px"].sum()),
                        "bg_bridging_accepted_px_total": int(sub["bg_bridging_accepted_px"].sum()),
                        "artificially_connected_instances": int(sub["artificially_connected"].sum()),
                        "connections_formed_total": int(sub["connections_formed_count"].sum()),
                        "instances_with_holes_removed": int((sub["holes_removed"] > 0).sum()),
                        "total_holes_removed": int(sub["holes_removed"].sum()),
                        "instances_with_holes_created": int((sub["holes_created"] > 0).sum()),
                        "total_holes_created": int(sub["holes_created"].sum()),
                        "other_cat_leak_px_total": int(sub["other_cat_leak_px"].sum()),
                    }
                )
    pd.DataFrame(comb_rows).to_csv(ROOT_DIR / "COMBINED_PREPROCESSING_COMPARISON.csv", index=False)

    # =========================================================================
    # 4. Dataset Integrity, Class Retention & Component Filtering Disproportionality
    # =========================================================================
    cohort_df = pd.read_csv(base_dir / "IMAGE_COHORT.csv")
    sha_map: Dict[str, List[str]] = {}
    dhash_list: List[Tuple[str, int]] = []
    exif_non1 = []
    for _, cr in cohort_df.iterrows():
        ip = Path(str(cr["image_path"]))
        sha = hashlib.sha256(ip.read_bytes()).hexdigest()
        sha_map.setdefault(sha, []).append(str(cr["image_id"]))
        with Image.open(ip) as im:
            ex = im.getexif()
            ori = int(ex.get(274, 1)) if ex else 1
            if ori != 1:
                exif_non1.append({"image_id": str(cr["image_id"]), "exif_orientation": ori})
            gray = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.int16)
            bits = (arr[:, 1:] > arr[:, :-1]).ravel()
            dv = 0
            for bt in bits:
                dv = (dv << 1) | int(bt)
            dhash_list.append((str(cr["image_id"]), dv))
    exact_dups = {k: v for k, v in sha_map.items() if len(v) > 1}
    near_dups = []
    d_vals = np.array([v for _, v in dhash_list], dtype=np.uint64)
    d_ids = [i for i, _ in dhash_list]
    for ii in range(len(d_vals)):
        for jj_off, x in enumerate(d_vals[ii] ^ d_vals[ii + 1 :]):
            hd = int(bin(int(x)).count("1"))
            if hd <= 4:
                near_dups.append({"image_a": d_ids[ii], "image_b": d_ids[ii + 1 + jj_off], "hamming": hd})

    # Detect libjpeg stderr decode warnings across cohort
    lj_code = (
        "import cv2, pandas as pd\n"
        "df = pd.read_csv('outputs/instance_eval/IMAGE_COHORT.csv')\n"
        "for _, r in df.iterrows():\n"
        "    cv2.imread(str(r['image_path']), cv2.IMREAD_COLOR)\n"
    )
    lj_proc = subprocess.run([sys.executable, "-c", lj_code], cwd=str(ROOT_DIR), capture_output=True, text=True)
    lj_warnings = [ln for ln in lj_proc.stderr.splitlines() if "Corrupt JPEG" in ln]

    all_wnids = set(inst_df["wnid"].astype(str))
    valid_iids = set(hq_pir.index[hq_pir["is_valid_tier2"] == 1])
    valid_wnids = set(inst_df.loc[inst_df["instance_id"].isin(valid_iids), "wnid"].astype(str))
    excluded_wnids = sorted(all_wnids - valid_wnids)

    integrity_doc = {
        "cohort_images": int(len(cohort_df)),
        "cohort_instances": int(len(inst_df)),
        "exact_sha256_duplicate_groups": len(exact_dups),
        "near_dhash_le4_duplicate_pairs": len(near_dups),
        "exif_non1_orientation_entries": exif_non1,
        "libjpeg_corrupt_decode_warning_count": len(lj_warnings),
        "libjpeg_corrupt_decode_warnings": lj_warnings,
        "classes_before_mismatch_exclusion": int(len(all_wnids)),
        "classes_after_valid_tier2_exclusion": int(len(valid_wnids)),
        "classes_excluded_in_tier2_valid": inst_df[inst_df["wnid"].isin(excluded_wnids)][["wnid", "class_name", "instance_id"]].to_dict(orient="records"),
    }
    (base_dir / "COHORT_INTEGRITY_AUDIT.json").write_text(json.dumps(integrity_doc, indent=2), encoding="utf-8")

    # Disproportionality across occlusion, size, thinness, and multi-target
    strat_full = strat_df.merge(
        inst_df[["instance_id", "wnid", "class_name", "diff_small", "diff_large", "diff_partially_occluded", "diff_thin_structure", "diff_fur_feather_fine"]],
        on="instance_id",
        how="left",
    )
    t2_s = strat_full[strat_full["is_valid_tier2"] == 1]
    disp_rows = []
    for cond in ["diff_partially_occluded", "diff_small", "diff_large", "diff_thin_structure", "diff_fur_feather_fine", "is_multi_target"]:
        for val, grp in t2_s.groupby(cond):
            c0 = grp[grp["strategy"] == "C0"].set_index("instance_id")
            c1 = grp[grp["strategy"] == "C1"].set_index("instance_id")
            c2 = grp[grp["strategy"] == "C2"].set_index("instance_id")
            c3 = grp[grp["strategy"] == "C3"].set_index("instance_id")
            c0_area = float(c0["filtered_area_px"].sum())
            disp_rows.append(
                {
                    "condition": cond,
                    "value": int(val),
                    "n_instances": len(c0),
                    "multi_comp_rate": float(c0["is_multi_component"].mean()),
                    "c0_miou": float(c0["t2_unclipped_iou"].mean()),
                    "c1_miou": float(c1["t2_unclipped_iou"].mean()),
                    "c2_miou": float(c2["t2_unclipped_iou"].mean()),
                    "c3_miou": float(c3["t2_unclipped_iou"].mean()),
                    "c1_delta_miou_vs_c0": float((c1["t2_unclipped_iou"] - c0["t2_unclipped_iou"]).mean()),
                    "c2_delta_miou_vs_c0": float((c2["t2_unclipped_iou"] - c0["t2_unclipped_iou"]).mean()),
                    "c3_delta_miou_vs_c0": float((c3["t2_unclipped_iou"] - c0["t2_unclipped_iou"]).mean()),
                    "c1_area_removed_pct": float(100.0 * (c0_area - float(c1["filtered_area_px"].sum())) / max(1.0, c0_area)),
                    "c2_area_removed_pct": float(100.0 * (c0_area - float(c2["filtered_area_px"].sum())) / max(1.0, c0_area)),
                    "c3_area_removed_pct": float(100.0 * (c0_area - float(c3["filtered_area_px"].sum())) / max(1.0, c0_area)),
                    "c2_instances_modified_pct": float(100.0 * (c2["filtered_area_px"] < c0["filtered_area_px"]).mean()),
                    "c3_instances_modified_pct": float(100.0 * (c3["filtered_area_px"] < c0["filtered_area_px"]).mean()),
                }
            )
    pd.DataFrame(disp_rows).to_csv(base_dir / "COMPONENT_FILTERING_DISPROPORTIONALITY.csv", index=False)
    print(f"[Exp C+Combined] All CSV deliverables + integrity audit saved cleanly in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
