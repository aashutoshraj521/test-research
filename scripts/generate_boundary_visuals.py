"""Generate quantitative charts and detailed multi-panel boundary dilation visualizations in BOUNDARY_VISUAL_COMPARISONS/."""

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


def generate_summary_chart(vis_dir: Path) -> None:
    comp = pd.read_csv(ROOT_DIR / "DILATION_COMPARISON.csv")
    size_df = pd.read_csv(ROOT_DIR / "DILATION_SIZE_ANALYSIS.csv")
    boot_df = pd.read_csv(ROOT_DIR / "BOUNDARY_PAIRED_BOOTSTRAP_CIS.csv")

    vars_order = ["D0", "D1", "D2", "D3", "D5", "D_adapt"]
    comp = comp.set_index("variant").loc[vars_order].reset_index()
    x = np.arange(len(vars_order))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=135)

    # Panel A: Tier-1 Accuracy vs FG Loss & Contamination
    ax = axes[0, 0]
    w = 0.20
    ax.bar(x - 1.5 * w, comp["t1_miou"], w, label="mIoU (^)", color="#1f77b4")
    ax.bar(x - 0.5 * w, comp["t1_boundary_iou"], w, label="Boundary IoU (^)", color="#2ca02c")
    ax.bar(x + 0.5 * w, comp["t1_boundary_f1"], w, label="Boundary F1 (^)", color="#9467bd")
    ax.bar(x + 1.5 * w, comp["t1_fg_contamination"], w, label="FG Contamination (v)", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(vars_order, fontweight="bold")
    ax.set_ylim(0.0, 1.16)
    ax.set_ylabel("Score / Rate")
    ax.set_title("A. Tier-1 Verified Accuracy vs. Contamination (N=153)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    for idx_v, r in comp.iterrows():
        ax.text(idx_v - 1.5 * w, r["t1_miou"] + 0.012, f"{r['t1_miou']:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
        ax.text(idx_v + 1.5 * w, r["t1_fg_contamination"] + 0.012, f"{r['t1_fg_contamination']*100:.1f}%", ha="center", va="bottom", fontsize=7, rotation=90)

    # Panel B: Boundary Ring Composition (Genuine FG vs Unwanted BG pixels)
    ax = axes[0, 1]
    fg_k = comp["t1_ring_fg_recovered_px_total"] / 1000.0
    bg_k = comp["t1_ring_bg_introduced_px_total"] / 1000.0
    ax.bar(x, fg_k, 0.55, label="Genuine FG Recovered (k px)", color="#2ca02c")
    ax.bar(x, bg_k, 0.55, bottom=fg_k, label="Unwanted BG Introduced (k px)", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(vars_order, fontweight="bold")
    ax.set_ylabel("Additional Pixels Across Tier-1 (Thousands)")
    ax.set_title("B. Boundary Uncertainty Ring Composition (Tier-1)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")
    for idx_v, r in comp.iterrows():
        tot = (r["t1_ring_fg_recovered_px_total"] + r["t1_ring_bg_introduced_px_total"]) / 1000.0
        pct = r["t1_ring_fg_precision_micro_pct"]
        if pd.notna(pct):
            ax.text(idx_v, tot + 12, f"{pct:.1f}% FG", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel C: Size-Stratified Delta mIoU vs D0
    ax = axes[1, 0]
    t1_sz = size_df[size_df["eval_tier"] == "tier1"]
    non_d0 = ["D1", "D2", "D3", "D5", "D_adapt"]
    x2 = np.arange(len(non_d0))
    strata_meta = [
        ("size_small_lt4096", "Small (<4,096 px, n=46)", "#d62728", "o"),
        ("size_medium_4k_32k", "Medium (4k-32k px, n=64)", "#ff7f0e", "s"),
        ("size_large_ge32k", "Large (>=32,768 px, n=43)", "#2ca02c", "^"),
        ("thin_structure", "Thin Structure (n=61)", "#9467bd", "D"),
    ]
    for s_key, s_lbl, col, mk in strata_meta:
        sub = t1_sz[t1_sz["stratum"] == s_key].set_index("variant").loc[non_d0]
        ax.plot(x2, sub["delta_miou_vs_d0"], marker=mk, linewidth=2, label=s_lbl, color=col)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x2)
    ax.set_xticklabels(non_d0, fontweight="bold")
    ax.set_ylabel("Delta mIoU vs. D0")
    ax.set_title("C. Object-Size & Thinness Impact on mIoU Change (Tier-1)", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel D: Source-Image-Clustered Paired Bootstrap 95% CIs vs D0
    ax = axes[1, 1]
    b_t1 = boot_df[(boot_df["eval_slice"] == "tier1_all") & (boot_df["variant_b"] == "D0") & (boot_df["metric"].isin(["t1_iou", "t1_boundary_iou", "t1_boundary_f1"]))]
    offsets = {"t1_iou": -0.22, "t1_boundary_iou": 0.0, "t1_boundary_f1": 0.22}
    colors = {"t1_iou": "#1f77b4", "t1_boundary_iou": "#2ca02c", "t1_boundary_f1": "#9467bd"}
    labels_m = {"t1_iou": "mIoU diff", "t1_boundary_iou": "Boundary IoU diff", "t1_boundary_f1": "Boundary F1 diff"}
    plotted = set()
    for _, br in b_t1.iterrows():
        va = br["variant_a"]
        if va not in non_d0:
            continue
        xi = non_d0.index(va) + offsets[br["metric"]]
        d = br["diff_a_minus_b"]
        lo = d - br["ci95_low"]
        hi = br["ci95_high"] - d
        lbl = labels_m[br["metric"]] if br["metric"] not in plotted else None
        plotted.add(br["metric"])
        ax.errorbar(xi, d, yerr=[[lo], [hi]], fmt="o", color=colors[br["metric"]], capsize=4, markersize=5, label=lbl)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x2)
    ax.set_xticklabels(non_d0, fontweight="bold")
    ax.set_ylabel("Paired Mean Difference vs. D0 (95% Clustered CI)")
    ax.set_title("D. Clustered Paired Bootstrap CIs vs. D0 (G=128 Images)", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(vis_dir / "boundary_summary_chart.png")
    plt.close(fig)


def render_boundary_case(
    iid: str,
    prefix: str,
    out_path: Path,
    inst_row: pd.Series,
    gt_path: Path,
    pred_mask_path: Path,
    dil_sub: pd.DataFrame,
) -> None:
    bgr = cv2.imread(str(inst_row["image_path"]), cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    m0 = cv2.imread(str(pred_mask_path), cv2.IMREAD_UNCHANGED) > 0
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) > 0
    x1, y1, x2, y2 = json.loads(inst_row["bbox_xyxy_json"])

    edt = dilate_exact_edt(m0, max_r=5)
    r_adapt = adaptive_radius_rule(int(m0.sum()))

    # Tight zoom crop around GT/pred union + padding
    uni = m0 | gt
    ys, xs = np.where(uni)
    pad = max(14, int(0.15 * max(int(ys.max() - ys.min()), int(xs.max() - xs.min()))))
    zy1, zy2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    zx1, zx2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)

    # Full-view original + box
    box_vis = img_rgb.copy()
    cv2.rectangle(box_vis, (x1, y1), (x2, y2), (0, 255, 70), 2)

    # GT overlay
    gt_vis = img_rgb.copy().astype(np.float32)
    gt_vis[gt] = 0.55 * gt_vis[gt] + 0.45 * np.array([255, 215, 0], dtype=np.float32)
    gt_vis = gt_vis.astype(np.uint8)
    cv2.rectangle(gt_vis, (x1, y1), (x2, y2), (0, 255, 70), 2)

    def make_ring_vis(r_px: int, zoom: bool = True) -> np.ndarray:
        md = m0 if r_px == 0 else (edt <= float(r_px))
        ring = md & (~m0)
        tp_ring = ring & gt
        fp_ring = ring & (~gt)
        vis = img_rgb.copy().astype(np.float32)
        vis[m0] = 0.65 * vis[m0] + 0.35 * np.array([60, 140, 255], dtype=np.float32)
        vis[tp_ring] = 0.20 * vis[tp_ring] + 0.80 * np.array([0, 235, 80], dtype=np.float32)
        vis[fp_ring] = 0.20 * vis[fp_ring] + 0.80 * np.array([255, 45, 45], dtype=np.float32)
        out = vis.astype(np.uint8)
        # GT contour in thin yellow
        cnts, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (255, 220, 0), 1)
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1)
        return out[zy1:zy2, zx1:zx2] if zoom else out

    dmap = dil_sub.set_index("variant")
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.8), dpi=125)

    # Row 0: Full image+box, Verified GT, D0 zoom, D_adapt zoom
    axes[0, 0].imshow(box_vis)
    axes[0, 0].set_title(f"1. Original + XML Box\n{inst_row['class_name']} (GT={int(gt.sum())}px)", fontsize=9, fontweight="bold", pad=6)
    axes[0, 1].imshow(gt_vis)
    axes[0, 1].set_title(f"2. Tier-1 Verified Instance GT\nSize={dmap.loc['D0','t1_size_bin']} | Thin={int(inst_row['diff_thin_structure'])}", fontsize=9, fontweight="bold", pad=6)
    axes[0, 2].imshow(make_ring_vis(0, zoom=True))
    axes[0, 2].set_title(f"3. D0 (Original, r=0)\nIoU={dmap.loc['D0','t1_iou']:.3f} | Prec={dmap.loc['D0','t1_precision']:.3f} | Rec={dmap.loc['D0','t1_recall']:.3f}", fontsize=9, pad=6)
    axes[0, 3].imshow(make_ring_vis(r_adapt, zoom=True))
    axes[0, 3].set_title(f"4. D_adapt (r={r_adapt}px)\nIoU={dmap.loc['D_adapt','t1_iou']:.3f} (d={dmap.loc['D_adapt','t1_delta_iou']:+.3f})", fontsize=9, pad=6)

    # Row 1: D1, D2, D3, D5 zoomed boundary rings (Green=FG recovered, Red=BG added)
    for c_i, vname in enumerate(["D1", "D2", "D3", "D5"]):
        r_v = int(dmap.loc[vname, "radius_px"])
        axes[1, c_i].imshow(make_ring_vis(r_v, zoom=True))
        fg_r = int(dmap.loc[vname, "t1_ring_fg_recovered_px"])
        bg_r = int(dmap.loc[vname, "t1_ring_bg_introduced_px"])
        rp = dmap.loc[vname, "t1_ring_fg_precision_pct"]
        rp_str = f"{rp:.1f}%" if pd.notna(rp) else "N/A"
        out_fg = int(dmap.loc[vname, "t1_outside_box_ring_fg_px"])
        axes[1, c_i].set_title(
            f"{vname} (r={r_v}px) | IoU={dmap.loc[vname,'t1_iou']:.3f} ({dmap.loc[vname,'t1_delta_iou']:+.3f})\n"
            f"+FG={fg_r} (outBox={out_fg}), +BG={bg_r} ({rp_str} FG)",
            fontsize=8.5,
            pad=6,
        )

    for r_i in range(2):
        for c_i in range(4):
            axes[r_i, c_i].axis("off")

    fig.suptitle(
        f"[{prefix}] {iid} | Blue=D0 Mask, Green=Recovered FG Ring, Red=Introduced BG Ring, Yellow=GT Contour",
        fontsize=11,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.6)
    fig.savefig(out_path)
    plt.close(fig)


def main():
    base_dir = ROOT_DIR / "outputs" / "instance_eval"
    vis_dir = ROOT_DIR / "BOUNDARY_VISUAL_COMPARISONS"
    vis_dir.mkdir(parents=True, exist_ok=True)

    generate_summary_chart(vis_dir)

    inst_df = pd.read_csv(base_dir / "INSTANCE_MANIFEST.csv").set_index("instance_id")
    t1_ver = pd.read_csv(base_dir / "TIER1_VERIFIED.csv").set_index("instance_id")
    run_hq = pd.read_csv(base_dir / "hq_sam2_instance_run.csv").set_index("instance_id")
    dil_df = pd.read_csv(ROOT_DIR / "PER_INSTANCE_DILATION_RESULTS.csv")
    t1_dil = dil_df[dil_df["is_tier1_verified"] == 1]

    cases: List[tuple] = [
        # Successful boundary recovery (D1 wins)
        ("success_d1_gain_01", "ILSVRC2012_val_00031429__box_00"),
        ("success_d1_gain_02", "ILSVRC2012_val_00001056__box_02"),
        ("success_d1_gain_03", "ILSVRC2012_val_00007536__box_03"),
        # Outside-bbox FG recovery
        ("outside_bbox_fg_01", "ILSVRC2012_val_00049770__box_00"),
        ("outside_bbox_fg_02", "ILSVRC2012_val_00033955__box_00"),
        ("outside_bbox_fg_03", "ILSVRC2012_val_00040969__box_00"),
        # Small/thin object dilation failures (D1/D2 hurt)
        ("small_thin_fail_01", "ILSVRC2012_val_00044487__box_00"),
        ("small_thin_fail_02", "ILSVRC2012_val_00008035__box_00"),
        ("small_thin_fail_03", "ILSVRC2012_val_00024638__box_00"),
        # Ambiguous / baseline failure cases
        ("ambiguous_baseline_01", "ILSVRC2012_val_00029694__box_00"),
        ("ambiguous_baseline_02", "ILSVRC2012_val_00015275__box_01"),
    ]

    used_iids = {iid for _, iid in cases}
    rng = np.random.default_rng(42)
    pool = [i for i in t1_ver.index.tolist() if i not in used_iids]
    rng.shuffle(pool)
    for k, iid in enumerate(pool[:3], start=1):
        cases.append((f"random_sample_{k:02d}", iid))

    for prefix, iid in cases:
        render_boundary_case(
            iid=iid,
            prefix=prefix,
            out_path=vis_dir / f"{prefix}_{iid}.png",
            inst_row=inst_df.loc[iid],
            gt_path=Path(t1_ver.loc[iid, "gt_mask_path"]),
            pred_mask_path=Path(run_hq.loc[iid, "mask_saved_path"]),
            dil_sub=t1_dil[t1_dil["instance_id"] == iid],
        )

    print(f"Generated {len(list(vis_dir.glob('*.png')))} visuals in {vis_dir}")


if __name__ == "__main__":
    main()
