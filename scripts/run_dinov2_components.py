"""Experiment C (Part 1): Frozen DINOv2 ViT-g/14 aspect-ratio-preserving masked patch feature extraction."""

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch  # MUST import torch before cv2/numpy/pandas on Windows (WinError 1114 c10.dll fix)
import torch.nn.functional as F
import cv2
import numpy as np
import pandas as pd
import timm

ROOT_DIR = Path(__file__).resolve().parent.parent

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prepare_component_input(
    img_rgb: np.ndarray,
    comp_mask: np.ndarray,
    bbox_xyxy: List[int],
    target_size: int = 518,
    patch_size: int = 14,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Extract tight rectangular crop, apply individual component mask (excluding background and
    other components), preserve aspect ratio via centered letterbox padding at ImageNet mean (0.0
    in normalized space), and compute foreground patch weights for masked token pooling.
    """
    x1, y1, x2, y2 = bbox_xyxy
    crop_rgb = img_rgb[y1:y2, x1:x2]
    cm = comp_mask[y1:y2, x1:x2]
    ch, cw = cm.shape

    # Normalize to float32 and set masked-out pixels strictly to 0.0 (ImageNet mean RGB)
    rgb_norm = (crop_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    rgb_norm[~cm] = 0.0

    scale = float(target_size) / float(max(cw, ch))
    nw = max(1, min(target_size, int(round(cw * scale))))
    nh = max(1, min(target_size, int(round(ch * scale))))

    interp_rgb = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    interp_mask = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST

    rgb_resized = cv2.resize(rgb_norm, (nw, nh), interpolation=interp_rgb)
    mask_resized = cv2.resize(cm.astype(np.float32), (nw, nh), interpolation=interp_mask)

    canvas_rgb = np.zeros((target_size, target_size, 3), dtype=np.float32)
    canvas_mask = np.zeros((target_size, target_size), dtype=np.float32)

    top = (target_size - nh) // 2
    left = (target_size - nw) // 2
    canvas_rgb[top : top + nh, left : left + nw] = rgb_resized
    canvas_mask[top : top + nh, left : left + nw] = mask_resized

    grid = target_size // patch_size
    patch_blocks = canvas_mask.reshape(grid, patch_size, grid, patch_size)
    patch_weights = patch_blocks.mean(axis=(1, 3)).astype(np.float32)
    if float(patch_weights.sum()) < 1e-6:
        patch_weights = patch_blocks.max(axis=(1, 3)).astype(np.float32)
    if float(patch_weights.sum()) < 1e-6:
        # Defensive center fallback (should never occur for non-empty mask)
        patch_weights[grid // 2, grid // 2] = 1.0

    # CHW float32
    chw_rgb = np.transpose(canvas_rgb, (2, 0, 1)).astype(np.float32)
    return chw_rgb, patch_weights.reshape(-1), scale


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def main():
    t0 = time.perf_counter()
    base_dir = ROOT_DIR / "outputs" / "instance_eval"
    comp_df = pd.read_csv(base_dir / "COMPONENT_METADATA.csv")
    inst_df = pd.read_csv(base_dir / "INSTANCE_MANIFEST.csv").set_index("instance_id")
    run_hq = pd.read_csv(base_dir / "hq_sam2_instance_run.csv").set_index("instance_id")

    ckpt_path = ROOT_DIR / "checkpoints" / "vit_giant_patch14_dinov2.safetensors"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing DINOv2 ViT-g/14 checkpoint: {ckpt_path}")

    print(f"Loading frozen DINOv2 ViT-g/14 from {ckpt_path} ...", flush=True)
    model = timm.create_model(
        "vit_giant_patch14_dinov2.lvd142m",
        pretrained=False,
        checkpoint_path=str(ckpt_path),
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    n_params = sum(p.numel() for p in model.parameters())
    num_prefix = int(getattr(model, "num_prefix_tokens", 1))
    print(f"Loaded vit_giant_patch14_dinov2.lvd142m: params={n_params:,}, num_prefix_tokens={num_prefix}, device={device}", flush=True)

    n_total = len(comp_df)
    embed_dim = int(model.num_features)
    resume_path = base_dir / ".dinov2_resume.npz"
    resume_img_i = 0
    if resume_path.exists():
        z = np.load(resume_path)
        masked_embs = z["masked_embs"]
        cls_embs = z["cls_embs"]
        fg_patch_counts = z["fg_patch_counts"]
        upscale_factors = z["upscale_factors"]
        resume_img_i = int(z["done_img_i"])
        print(f"[Exp C DINOv2] Resuming from image {resume_img_i} ...", flush=True)
    else:
        masked_embs = np.zeros((n_total, embed_dim), dtype=np.float16)
        cls_embs = np.zeros((n_total, embed_dim), dtype=np.float16)
        fg_patch_counts = np.zeros(n_total, dtype=np.int32)
        upscale_factors = np.zeros(n_total, dtype=np.float32)

    # Process grouped by image_id to keep image + mask caching fast and deterministic
    comp_df = comp_df.reset_index(drop=True)
    comp_df["_orig_idx"] = comp_df.index

    batch_size = 32
    batch_imgs: List[np.ndarray] = []
    batch_wts: List[np.ndarray] = []
    batch_indices: List[int] = []

    def flush_batch():
        if not batch_indices:
            return
        x_t = torch.from_numpy(np.stack(batch_imgs, axis=0)).to(device, non_blocking=True)
        w_t = torch.from_numpy(np.stack(batch_wts, axis=0)).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            feats = model.forward_features(x_t)
        feats_f = feats.float()
        cls_norm = F.normalize(feats_f[:, 0, :], dim=-1)
        patch_toks = feats_f[:, num_prefix:, :]
        w_col = w_t.unsqueeze(-1)
        pooled = (patch_toks * w_col).sum(dim=1) / w_col.sum(dim=1).clamp(min=1e-6)
        masked_norm = F.normalize(pooled, dim=-1)

        m_np = masked_norm.cpu().numpy().astype(np.float16)
        c_np = cls_norm.cpu().numpy().astype(np.float16)
        for pos, orig_i in enumerate(batch_indices):
            masked_embs[orig_i] = m_np[pos]
            cls_embs[orig_i] = c_np[pos]

        batch_imgs.clear()
        batch_wts.clear()
        batch_indices.clear()

    grouped_img = comp_df.groupby("image_id", sort=False)
    total_imgs = len(grouped_img)
    processed_comps = 0

    for img_i, (img_id, igrp) in enumerate(grouped_img, start=1):
        if img_i <= resume_img_i:
            processed_comps += len(igrp)
            continue
        first_iid = str(igrp.iloc[0]["instance_id"])
        img_path = str(inst_df.loc[first_iid, "image_path"])
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        for iid, inst_grp in igrp.groupby("instance_id", sort=False):
            m_u8 = cv2.imread(str(run_hq.loc[str(iid), "mask_saved_path"]), cv2.IMREAD_UNCHANGED)
            _, labels = cv2.connectedComponents((m_u8 > 0).astype(np.uint8), connectivity=8)

            for _, crow in inst_grp.iterrows():
                orig_idx = int(crow["_orig_idx"])
                cv_lbl = int(crow["cv_label"])
                bbox = json.loads(crow["component_bbox_xyxy_json"])
                cmask = labels == cv_lbl
                chw_rgb, p_wt, scale = prepare_component_input(img_rgb, cmask, bbox, target_size=518, patch_size=14)

                fg_patch_counts[orig_idx] = int((p_wt > 0.05).sum())
                upscale_factors[orig_idx] = float(scale)

                batch_imgs.append(chw_rgb)
                batch_wts.append(p_wt)
                batch_indices.append(orig_idx)
                processed_comps += 1

                if len(batch_indices) >= batch_size:
                    flush_batch()

        if img_i % 100 == 0 or img_i == total_imgs:
            flush_batch()
            if img_i % 200 == 0 and img_i < total_imgs:
                tmp_resume = base_dir / ".dinov2_resume.tmp.npz"
                np.savez(
                    tmp_resume,
                    done_img_i=np.array(img_i, dtype=np.int32),
                    masked_embs=masked_embs,
                    cls_embs=cls_embs,
                    fg_patch_counts=fg_patch_counts,
                    upscale_factors=upscale_factors,
                )
                tmp_resume.replace(resume_path)
            print(
                f"[Exp C DINOv2] {img_i}/{total_imgs} images | {processed_comps}/{n_total} components | "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    flush_batch()
    if resume_path.exists():
        resume_path.unlink()
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0**2)) if device.type == "cuda" else 0.0

    # Save embeddings archive
    emb_path = base_dir / "dinov2_component_embeddings.npz"
    np.savez_compressed(
        emb_path,
        component_id=comp_df["component_id"].to_numpy(),
        masked_embeddings=masked_embs,
        cls_embeddings=cls_embs,
    )

    # Compute cosine similarity of every component vs its instance's reference component C1
    m_f32 = masked_embs.astype(np.float32)
    c_f32 = cls_embs.astype(np.float32)
    ref_rows = comp_df[comp_df["is_reference"] == 1].set_index("instance_id")
    ref_idx_map = {str(iid): int(r["_orig_idx"]) for iid, r in ref_rows.iterrows()}

    cos_masked = np.zeros(n_total, dtype=np.float32)
    cos_cls = np.zeros(n_total, dtype=np.float32)
    for i in range(n_total):
        iid = str(comp_df.loc[i, "instance_id"])
        r_idx = ref_idx_map[iid]
        v1_m, vi_m = m_f32[r_idx], m_f32[i]
        v1_c, vi_c = c_f32[r_idx], c_f32[i]
        cos_masked[i] = float(np.dot(v1_m, vi_m) / max(1e-12, np.linalg.norm(v1_m) * np.linalg.norm(vi_m)))
        cos_cls[i] = float(np.dot(v1_c, vi_c) / max(1e-12, np.linalg.norm(v1_c) * np.linalg.norm(vi_c)))

    comp_df["dinov2_cos_sim_masked"] = cos_masked
    comp_df["dinov2_cos_sim_cls"] = cos_cls
    comp_df["dinov2_fg_patch_count"] = fg_patch_counts
    comp_df["crop_upscale_factor"] = upscale_factors
    comp_df["insufficient_visual_info_lt25px"] = (comp_df["component_area_px"] < 25).astype(int)
    comp_df = comp_df.drop(columns=["_orig_idx"])
    comp_df.to_csv(base_dir / "COMPONENT_METADATA_SCORED.csv", index=False)

    meta = {
        "architecture": "vit_giant_patch14_dinov2.lvd142m",
        "timm_version": timm.__version__,
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "num_parameters": n_params,
        "embed_dim": embed_dim,
        "patch_size": 14,
        "input_resolution": [518, 518],
        "patch_grid": [37, 37],
        "num_prefix_tokens": num_prefix,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_size_bytes": ckpt_path.stat().st_size,
        "checkpoint_sha256": file_sha256(ckpt_path),
        "preprocessing": {
            "crop_strategy": "tight_component_bbox",
            "background_and_other_comp_masking": "zeroed_in_imagenet_normalized_space (ImageNet mean RGB)",
            "aspect_ratio_preservation": "resize_longest_side_to_518_centered_letterbox_pad",
            "interpolation_rgb": "bicubic (upscale) / area (downscale)",
            "pooling": "foreground_patch_fraction_weighted_average_over_37x37_patch_tokens + L2_norm",
            "precision": "bfloat16_autocast_with_float32_pooling",
        },
        "total_components_embedded": n_total,
        "peak_vram_mb": peak_vram_mb,
        "wall_time_s": time.perf_counter() - t0,
    }
    (base_dir / "dinov2_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Exp C DINOv2] Finished all {n_total} embeddings in {meta['wall_time_s']:.1f}s | Peak VRAM={peak_vram_mb:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
