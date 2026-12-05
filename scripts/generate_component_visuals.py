"""Generate summary ROC/PR/strategy charts and per-instance component visual comparisons in COMPONENT_VISUAL_COMPARISONS/."""

import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from run_boundary_experiment import adaptive_radius_rule, dilate_exact_edt

COMP_PALETTE = [
    (31, 119, 180),   # C1 ref: blue
    (255, 65, 54),    # C2: red
    (46, 204, 64),    # C3: green
    (255, 195, 0),    # C4: gold
    (170, 70, 255),   # C5: violet
    (255, 133, 27),   # C6: orange
    (0, 210, 220),    # C7: cyan
]


def generate_component_summary_charts(vis_dir: Path) -> None:
    comp_df = pd.read_csv(ROOT_DIR / "PER_COMPONENT_RESULTS.csv")
    thresh_df = pd.read_csv(ROOT_DIR / "SIMILARITY_THRESHOLD_ANALYSIS.csv")
    sim_df = pd.read_csv(ROOT_DIR / "COMPONENT_SIMILARITY_ANALYSIS.csv")
    strat_df = pd.read_csv(ROOT_DIR / "COMPONENT_STRATEGY_COMPARISON.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=135)

    # Panel A: Cosine Similarity Distribution on Reference Subset (Calibration + Held-out)
    ax = axes[0, 0]
    ref = comp_df[comp_df["manual_label"].isin(["genuine_target_part", "unwanted_background", "other_object"])].copy()
    tau_sim = float(comp_df["c2_threshold_used"].iloc[0])
    bins = np.linspace(0.0, 1.0, 26)
    for lbl, name, col in [
        ("genuine_target_part", "Genuine Target Part (n=108)", "#2ca02c"),
        ("unwanted_background", "Unwanted Background (n=83)", "#d62728"),
        ("other_object", "Other Object (n=13)", "#ff7f0e"),
    ]:
        vals = ref.loc[ref["manual_label"] == lbl, "dinov2_cos_sim_masked"].to_numpy()
        ax.hist(vals, bins=bins, alpha=0.50, label=name, color=col, edgecolor="black", linewidth=0.5)
    ax.axvline(tau_sim, color="navy", linestyle="--", linewidth=2, label=f"Calibrated Threshold (tau={tau_sim:.2f})")
    ax.set_xlabel("DINOv2 ViT-g/14 Cosine Similarity to C1")
    ax.set_ylabel("Secondary Component Count")
    ax.set_title("A. DINOv2 Similarity Distribution by True Component Label", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: Precision-Recall Curve on Held-Out Evaluation
    ax = axes[0, 1]
    ev_t = thresh_df[thresh_df["eval_split"] == "held_out_eval"]
    for m_key, lbl, col, ls in [
        ("dinov2_cos_sim_masked", "DINOv2 Masked Pool (C2)", "#1f77b4", "-"),
        ("dinov2_cos_sim_cls", "DINOv2 CLS Token (Ablation)", "#9467bd", "--"),
        ("c3_sim_plus_geom_score", "DINOv2 + Geometry (C3)", "#2ca02c", "-"),
    ]:
        sub = ev_t[ev_t["method"] == m_key].sort_values("threshold", ascending=False)
        auprc = float(sub["auprc"].iloc[0])
        base_prec = float(sub["n_pos"].iloc[0]) / float(sub["n_total"].iloc[0])
        recs = np.concatenate([[0.0], sub["recall"].to_numpy(), [1.0]])
        precs = np.concatenate([[1.0], np.where((sub["tp"] + sub["fp"]) > 0, sub["precision"], 1.0), [base_prec]])
        ax.plot(recs, precs, linestyle=ls, linewidth=2.2, color=col, label=f"{lbl} (AP={auprc:.3f})")
    ax.set_xlabel("Recall (Genuine FG Retention)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("B. Held-Out Evaluation Precision-Recall Curve (n=88 Unambiguous)", fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(alpha=0.3)

    # Panel C: ROC Curve on Held-Out Evaluation
    ax = axes[1, 0]
    for m_key, lbl, col, ls in [
        ("dinov2_cos_sim_masked", "DINOv2 Masked Pool (C2)", "#1f77b4", "-"),
        ("dinov2_cos_sim_cls", "DINOv2 CLS Token (Ablation)", "#9467bd", "--"),
        ("c3_sim_plus_geom_score", "DINOv2 + Geometry (C3)", "#2ca02c", "-"),
    ]:
        sub = ev_t[ev_t["method"] == m_key].sort_values("threshold", ascending=False)
        auroc = float(sub["auroc"].iloc[0])
        fars = np.concatenate([[0.0], sub["far"].to_numpy(), [1.0]])
        tprs = np.concatenate([[0.0], sub["recall"].to_numpy(), [1.0]])
        ax.plot(fars, tprs, linestyle=ls, linewidth=2.2, color=col, label=f"{lbl} (AUROC={auroc:.3f})")
    ax.plot([0, 1], [0, 1], "k:", linewidth=1, label="Random Chance (0.500)")
    ax.set_xlabel("False Acceptance Rate (FAR = 1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.set_title("C. Held-Out Evaluation ROC Curve (Image-Grouped Split)", fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.3)

    # Panel D: Strategy Comparison C0..C3 on Multi-Component Instances
    ax = axes[1, 1]
    strats = ["C0", "C1", "C2", "C3"]
    t1_mc = strat_df[strat_df["eval_slice"] == "tier1_multi_component"].set_index("strategy").loc[strats]
    t2_mc = strat_df[strat_df["eval_slice"] == "tier2_valid_multi_component"].set_index("strategy").loc[strats]
    x = np.arange(len(strats))
    w = 0.25
    ax.bar(x - w, t1_mc["miou"], w, label="Tier-1 Multi-Comp mIoU (n=44)", color="#1f77b4")
    ax.bar(x, t1_mc["fg_loss"], w, label="Tier-1 Multi-Comp FG Loss (v)", color="#ff7f0e")
    ax.bar(x + w, t2_mc["miou"], w, label="Tier-2 Multi-Comp mIoU (n=740)", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(["C0\n(All)", "C1\n(Largest Only)", "C2\n(Sim-Filtered)", "C3\n(Sim+Geom)"], fontweight="bold")
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Score / Rate")
    ax.set_title("D. Component Filtering Strategy Comparison (Multi-Comp Subsets)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    for i, s_name in enumerate(strats):
        ax.text(i - w, t1_mc.loc[s_name, "miou"] + 0.015, f"{t1_mc.loc[s_name,'miou']:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i, t1_mc.loc[s_name, "fg_loss"] + 0.015, f"{t1_mc.loc[s_name,'fg_loss']*100:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w, t2_mc.loc[s_name, "miou"] + 0.015, f"{t2_mc.loc[s_name,'miou']:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(vis_dir / "component_summary_charts.png")
    plt.close(fig)


def render_instance_component_panel(
    iid: str,
    prefix: str,
    out_path: Path,
    inst_row: pd.Series,
    cohort_boxes: List[List[int]],
    mask_path: Path,
    comp_grp: pd.DataFrame,
    final_radius: int,
    final_strat: str = "C2",
) -> None:
    bgr = cv2.imread(str(inst_row["image_path"]), cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    m_raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED) > 0
    _, labels = cv2.connectedComponents(m_raw.astype(np.uint8), connectivity=8)

    # Panel 0: Image + Target Box + Peer Boxes
    box_vis = img_rgb.copy()
    b_idx = int(inst_row["box_idx"])
    for j, pb in enumerate(cohort_boxes):
        if j != b_idx:
            cv2.rectangle(box_vis, (pb[0], pb[1]), (pb[2], pb[3]), (0, 210, 255), 1)
    tx1, ty1, tx2, ty2 = cohort_boxes[b_idx]
    cv2.rectangle(box_vis, (tx1, ty1), (tx2, ty2), (0, 255, 70), 2)

    # Panel 1: Color-coded connected components + IDs
    cc_vis = img_rgb.copy().astype(np.float32)
    comp_sorted = comp_grp.sort_values("comp_rank").reset_index(drop=True)
    for idx_c, cr in comp_sorted.head(7).iterrows():
        cm = labels == int(cr["cv_label"])
        col = np.array(COMP_PALETTE[idx_c % len(COMP_PALETTE)], dtype=np.float32)
        cc_vis[cm] = 0.40 * cc_vis[cm] + 0.60 * col
    cc_vis_u8 = cc_vis.astype(np.uint8)
    placed_boxes = []
    for idx_c, cr in comp_sorted.head(5).iterrows():
        cx, cy = int(round(cr["component_centroid_x"])), int(round(cr["component_centroid_y"]))
        col_t = COMP_PALETTE[idx_c % len(COMP_PALETTE)]
        txt = "C1" if int(cr["is_reference"]) == 1 else f"C{int(cr['comp_rank'])}:{cr['dinov2_cos_sim_masked']:.2f}"
        tx = max(4, min(w - 72, cx - 18))
        ty = max(16, min(h - 6, cy))
        # Stagger vertical offset if label collides with a previously placed label
        for px, py in placed_boxes:
            if abs(tx - px) < 62 and abs(ty - py) < 16:
                ty = max(16, ty - 18) if ty > 34 else min(h - 6, ty + 18)
        placed_boxes.append((tx, ty))
        cv2.putText(cc_vis_u8, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        cv2.putText(cc_vis_u8, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col_t, 1)

    # Build C1, C2, C3, Component-Filtered, and Final Combined Masks
    ref_lbl = int(comp_sorted.loc[comp_sorted["is_reference"] == 1, "cv_label"].iloc[0])
    m_c1 = labels == ref_lbl
    c2_lbls = comp_sorted.loc[comp_sorted["c2_accepted"] == 1, "cv_label"].to_numpy(dtype=np.int32)
    c3_lbls = comp_sorted.loc[comp_sorted["c3_accepted"] == 1, "cv_label"].to_numpy(dtype=np.int32)
    m_c2 = np.isin(labels, c2_lbls)
    m_c3 = np.isin(labels, c3_lbls)

    m_filt = m_c2 if final_strat == "C2" else m_c3
    m_rej = m_raw & (~m_filt)
    r_adapt = adaptive_radius_rule(int(m_filt.sum()))
    if final_radius > 0:
        edt_f = dilate_exact_edt(m_filt, max_r=final_radius)
        m_final = (edt_f <= float(final_radius)) & (~m_rej)
        final_lbl = f"{final_strat}+D{final_radius}"
    else:
        m_final = m_filt
        final_lbl = f"{final_strat}+D0"
    if r_adapt > 0:
        edt_ad = dilate_exact_edt(m_filt, max_r=r_adapt)
        m_final_adapt = (edt_ad <= float(r_adapt)) & (~m_rej)
    else:
        m_final_adapt = m_filt

    def fg_render(mask_b: np.ndarray) -> np.ndarray:
        out = np.full_like(img_rgb, 128)
        out[mask_b] = img_rgb[mask_b]
        return out

    # Accepted vs Rejected overlay
    acc_rej_vis = img_rgb.copy().astype(np.float32)
    acc_rej_vis[m_c1] = 0.55 * acc_rej_vis[m_c1] + 0.45 * np.array([40, 140, 255], dtype=np.float32)
    acc_sec = m_filt & (~m_c1)
    acc_rej_vis[acc_sec] = 0.35 * acc_rej_vis[acc_sec] + 0.65 * np.array([0, 230, 80], dtype=np.float32)
    acc_rej_vis[m_rej] = 0.35 * acc_rej_vis[m_rej] + 0.65 * np.array([255, 45, 45], dtype=np.float32)
    acc_rej_vis = acc_rej_vis.astype(np.uint8)

    fig, axes = plt.subplots(2, 5, figsize=(19.5, 8.4), dpi=125)

    # Row 0: Original+Box, C0 Raw FG, Connected Components, Accepted/Rejected, Component-Filtered Mask
    axes[0, 0].imshow(box_vis)
    axes[0, 0].set_title(f"1. Original + Box ({inst_row['class_name']})\nComps={len(comp_sorted)}", fontsize=9, fontweight="bold", pad=6)
    axes[0, 1].imshow(fg_render(m_raw))
    axes[0, 1].set_title(f"2. Original HQ-SAM 2 (C0)\nArea={int(m_raw.sum())}px", fontsize=9, pad=6)
    axes[0, 2].imshow(cc_vis_u8)
    axes[0, 2].set_title("3. 1px 8-Connected Components\n+ DINOv2 Cosine Sim", fontsize=9, pad=6)
    axes[0, 3].imshow(acc_rej_vis)
    axes[0, 3].set_title(f"4. {final_strat} Decisions\nBlue=C1, Green=Accepted, Red=Rejected", fontsize=9, pad=6)
    axes[0, 4].imshow(fg_render(m_filt))
    axes[0, 4].set_title(f"5. Component-Filtered ({final_strat})\nArea={int(m_filt.sum())}px | Rej={int(m_rej.sum())}px", fontsize=9, pad=6)

    # Row 1: Ref C1 Crop, Secondary Crop 1, Secondary Crop 2 (prioritize C2!=C3 or rejected), Largest-Only C1, Final Combined Output
    sec_all = comp_sorted[comp_sorted["is_reference"] == 0].copy()
    rx1, ry1, rx2, ry2 = json.loads(comp_sorted.loc[comp_sorted["is_reference"] == 1, "component_bbox_xyxy_json"].iloc[0])
    c1_crop = np.full((ry2 - ry1, rx2 - rx1, 3), 128, dtype=np.uint8)
    c1_sub = m_c1[ry1:ry2, rx1:rx2]
    c1_crop[c1_sub] = img_rgb[ry1:ry2, rx1:rx2][c1_sub]
    axes[1, 0].imshow(c1_crop)
    axes[1, 0].set_title(f"6. Ref C1 Crop ({int(m_c1.sum())}px)", fontsize=9, pad=6)

    def render_sec_crop(ax_tgt, sr: pd.Series, slot_num: int):
        sx1, sy1, sx2, sy2 = json.loads(sr["component_bbox_xyxy_json"])
        sc_crop = np.full((sy2 - sy1, sx2 - sx1, 3), 128, dtype=np.uint8)
        sc_sub = (labels[sy1:sy2, sx1:sx2] == int(sr["cv_label"]))
        sc_crop[sc_sub] = img_rgb[sy1:sy2, sx1:sx2][sc_sub]
        acc2_txt = "ACC" if int(sr["c2_accepted"]) == 1 else "REJ"
        acc3_txt = "ACC" if int(sr["c3_accepted"]) == 1 else "REJ"
        lbl_note = str(sr["manual_label"]) if pd.notna(sr.get("manual_label")) else f"dist={sr['distance_from_ref_px']:.1f}px"
        ax_tgt.imshow(sc_crop)
        ax_tgt.set_title(
            f"{slot_num}. C{int(sr['comp_rank'])} ({int(sr['component_area_px'])}px) | sim={sr['dinov2_cos_sim_masked']:.3f}, c3={sr['c3_combined_score']:.3f}\n"
            f"C2={acc2_txt} | C3={acc3_txt} | {lbl_note}",
            fontsize=8.0,
            pad=6,
        )

    if len(sec_all) >= 1:
        sr1 = sec_all.iloc[0]
        render_sec_crop(axes[1, 1], sr1, 7)
        rem = sec_all.iloc[1:]
        if len(rem) >= 1:
            # Prioritize secondary component where C2 != C3 or rejected, else largest remaining
            rem_diff = rem[(rem["c2_accepted"] != rem["c3_accepted"]) | (rem["c2_accepted"] == 0)]
            sr2 = rem_diff.iloc[0] if len(rem_diff) > 0 else rem.iloc[0]
            render_sec_crop(axes[1, 2], sr2, 8)
        else:
            axes[1, 2].text(0.5, 0.5, "Only 1 Secondary Comp", ha="center", va="center", fontsize=9)
            axes[1, 2].set_title("8. Secondary Crop 2 (None)", fontsize=9, pad=6)
    else:
        axes[1, 1].text(0.5, 0.5, "No Secondary Comp", ha="center", va="center", fontsize=9)
        axes[1, 1].set_title("7. Secondary Crop 1 (None)", fontsize=9, pad=6)
        axes[1, 2].text(0.5, 0.5, "No Secondary Comp", ha="center", va="center", fontsize=9)
        axes[1, 2].set_title("8. Secondary Crop 2 (None)", fontsize=9, pad=6)

    axes[1, 3].imshow(fg_render(m_c1))
    axes[1, 3].set_title(f"9. Largest-Only (C1)\nArea={int(m_c1.sum())}px", fontsize=9, pad=6)

    # Panel 10: Final Combined Output (show D_adapt boundary ring if r_adapt > 0 alongside C2+D0 area)
    if r_adapt > 0:
        ring_ad = m_final_adapt & (~m_filt)
        fin_vis = fg_render(m_final_adapt).astype(np.float32)
        fin_vis[ring_ad] = 0.30 * fin_vis[ring_ad] + 0.70 * np.array([0, 230, 80], dtype=np.float32)
        axes[1, 4].imshow(fin_vis.astype(np.uint8))
        axes[1, 4].set_title(
            f"10. Final Combined\nFixed {final_lbl}={int(m_final.sum())}px | Adapt(r={r_adapt})={int(m_final_adapt.sum())}px",
            fontsize=8.3,
            fontweight="bold",
            pad=6,
        )
    else:
        axes[1, 4].imshow(fg_render(m_final))
        axes[1, 4].set_title(f"10. Final Combined ({final_lbl})\nArea={int(m_final.sum())}px (r_adapt=0)", fontsize=9, fontweight="bold", pad=6)

    for r_i in range(2):
        for c_i in range(5):
            axes[r_i, c_i].axis("off")

    fig.suptitle(f"[{prefix}] {iid} ({inst_row['class_name']})", fontsize=11.5, fontweight="bold", y=0.975)
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.4)
    fig.savefig(out_path)
    plt.close(fig)


def main():
    base_dir = ROOT_DIR / "outputs" / "instance_eval"
    vis_dir = ROOT_DIR / "COMPONENT_VISUAL_COMPARISONS"
    vis_dir.mkdir(parents=True, exist_ok=True)

    generate_component_summary_charts(vis_dir)

    comp_df = pd.read_csv(ROOT_DIR / "PER_COMPONENT_RESULTS.csv")
    inst_df = pd.read_csv(base_dir / "INSTANCE_MANIFEST.csv").set_index("instance_id")
    cohort_df = pd.read_csv(base_dir / "IMAGE_COHORT.csv").set_index("image_id")
    run_hq = pd.read_csv(base_dir / "hq_sam2_instance_run.csv").set_index("instance_id")

    # Select diverse cases: successes, neighbor rejections, genuine failures, ambiguous, and random
    cases = [
        ("success_occlusion_camel", "ILSVRC2012_val_00002271__box_02"),
        ("success_occlusion_scorpion", "ILSVRC2012_val_00009232__box_00"),
        ("success_occlusion_radiator", "ILSVRC2012_val_00044162__box_00"),
        ("success_occlusion_fence", "ILSVRC2012_val_00046441__box_00"),
        ("success_bg_reject_balloon", "ILSVRC2012_val_00031463__box_00"),
        ("success_bg_reject_walkingstick", "ILSVRC2012_val_00014683__box_00"),
        ("c3_reject_c2_accept_daisy", "ILSVRC2012_val_00020005__box_00"),
        ("fail_bg_accept_hare", "ILSVRC2012_val_00047500__box_00"),
        ("fail_other_accept_cleaver", "ILSVRC2012_val_00000564__box_00"),
        ("hard_other_strawberry", "ILSVRC2012_val_00011348__box_06"),
        ("hard_diff_app_frilled_lizard", "ILSVRC2012_val_00029947__box_00"),
        ("ambiguous_barber_chair", "ILSVRC2012_val_00021099__box_00"),
        ("ambiguous_marimba_mallet", "ILSVRC2012_val_00040861__box_02"),
        ("lca_fail_umbrella", "ILSVRC2012_val_00015275__box_01"),
    ]

    used = {iid for _, iid in cases}
    mc_iids = sorted(list(set(comp_df.loc[(comp_df["is_reference"] == 0) & (comp_df["component_area_px"] >= 25), "instance_id"].tolist()) - used))
    rng = np.random.default_rng(42)
    rng.shuffle(mc_iids)
    for k, iid in enumerate(mc_iids[:3], start=1):
        cases.append((f"random_multicomp_{k:02d}", iid))

    # Recommended fixed-radius combined configuration: C2 + D0 (conservative semantic retention + 0px expansion)
    best_strat = "C2"
    best_r = 0

    comp_by_inst = {iid: grp for iid, grp in comp_df.groupby("instance_id", sort=False)}
    for prefix, iid in cases:
        if iid not in inst_df.index:
            continue
        irow = inst_df.loc[iid]
        render_instance_component_panel(
            iid=iid,
            prefix=prefix,
            out_path=vis_dir / f"{prefix}_{iid}.png",
            inst_row=irow,
            cohort_boxes=json.loads(cohort_df.loc[irow["image_id"], "boxes_xyxy_json"]),
            mask_path=Path(run_hq.loc[iid, "mask_saved_path"]),
            comp_grp=comp_by_inst[iid],
            final_radius=best_r,
            final_strat=best_strat,
        )

    print(f"Generated {len(list(vis_dir.glob('*.png')))} component visuals in {vis_dir}")


if __name__ == "__main__":
    main()
