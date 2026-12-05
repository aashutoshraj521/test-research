"""Prepare representative instance cohort and run per-box inference for HQ-SAM 2 and SAM 3.1 (PVS)."""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from run_model import compute_box_iou_xyxy, install_sam3_windows_shims, set_deterministic_seed


def compute_box_containment(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return float(inter / min(area_a, area_b))


def mask_stability_score(low_res_logits: torch.Tensor, delta: float = 1.0) -> float:
    flat = low_res_logits.float().reshape(-1)
    hi = float((flat > delta).sum().item())
    lo = float((flat > -delta).sum().item())
    return float(hi / lo) if lo > 0.0 else 0.0


def mask_mean_fg_prob(low_res_logits: torch.Tensor) -> float:
    flat = low_res_logits.float().reshape(-1)
    pos = flat[flat > 0.0]
    if pos.numel() == 0:
        return 0.0
    return float(torch.sigmoid(pos).mean().item())


def prepare_instance_cohort(seed: int = 42, single_target_count: int = 424) -> None:
    man = pd.read_csv(ROOT_DIR / "EVALUATION_MANIFEST.csv")
    multi_df = man[man["num_target_boxes"] >= 2].copy()
    single_df = man[man["num_target_boxes"] == 1].copy()

    rng = np.random.default_rng(seed)
    multi_wnids = set(multi_df["wnid"].tolist())
    single_only_wnids = sorted(list(set(single_df["wnid"].tolist()) - multi_wnids))

    by_wnid = defaultdict(list)
    for idx, row in single_df.iterrows():
        by_wnid[row["wnid"]].append(idx)

    selected_single_idx = set()
    # 1) Include 1 representative image for every class that appears ONLY in single-target images (316 classes)
    for wnid in single_only_wnids:
        pool = list(by_wnid[wnid])
        rng.shuffle(pool)
        selected_single_idx.add(pool[0])

    # 2) Fill remaining single-target budget with balanced difficult & clean strata
    diff_cols = [
        "diff_small",
        "diff_large",
        "diff_multi_category",
        "diff_camouflaged",
        "diff_thin_structure",
        "diff_fur_feather_fine",
        "diff_partially_occluded",
        "diff_similar_color",
        "diff_cluttered_bg",
        "diff_touch_boundary",
    ]
    single_df["any_diff"] = (single_df[diff_cols].sum(axis=1) > 0).astype(int)
    clean_pool = [i for i in single_df.index[single_df["any_diff"] == 0] if i not in selected_single_idx]
    rng.shuffle(clean_pool)
    for idx in clean_pool[:20]:
        if len(selected_single_idx) < single_target_count:
            selected_single_idx.add(idx)

    for col in ["diff_multi_category", "diff_camouflaged", "diff_thin_structure", "diff_small", "diff_large", "diff_partially_occluded"]:
        pool = [i for i in single_df.index[single_df[col] == 1] if i not in selected_single_idx]
        rng.shuffle(pool)
        for idx in pool[:14]:
            if len(selected_single_idx) < single_target_count:
                selected_single_idx.add(idx)

    rem_pool = [i for i in single_df.index if i not in selected_single_idx]
    rng.shuffle(rem_pool)
    for idx in rem_pool:
        if len(selected_single_idx) >= single_target_count:
            break
        selected_single_idx.add(idx)

    chosen_single_df = single_df.loc[sorted(selected_single_idx)].drop(columns=["any_diff"]).copy()
    cohort_df = pd.concat([multi_df, chosen_single_df], ignore_index=True)
    cohort_df = cohort_df.sort_values(["num_target_boxes", "image_id"], ascending=[False, True]).reset_index(drop=True)

    out_dir = ROOT_DIR / "outputs" / "instance_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    cohort_df.to_csv(out_dir / "IMAGE_COHORT.csv", index=False)

    # Expand per-box instance manifest with exact box-vs-semantic GT geometry
    inst_rows = []
    for _, row in cohort_df.iterrows():
        img_id = str(row["image_id"])
        cid = int(row["class_id"])
        w, h = int(row["width"]), int(row["height"])
        boxes = json.loads(row["boxes_xyxy_json"])

        with Image.open(row["mask_path"]) as mp:
            mrgb = np.array(mp.convert("RGB"))
        seg_ids = mrgb[:, :, 1].astype(np.int32) * 256 + mrgb[:, :, 0].astype(np.int32)
        gt_sem = (seg_ids == cid).astype(np.uint8)
        other_fg = ((seg_ids > 0) & (seg_ids != cid) & (seg_ids != 1000)).astype(np.uint8)
        ign_mask = (seg_ids == 1000).astype(np.uint8)
        gt_sem_img_px = int(gt_sem.sum())

        num_comp, comp_labels = cv2.connectedComponents(gt_sem, connectivity=8)
        # Map which GT components touch which boxes
        comp_box_hits = defaultdict(set)
        for b_idx, (x1, y1, x2, y2) in enumerate(boxes):
            c_vals = np.unique(comp_labels[y1:y2, x1:x2])
            for cv_id in c_vals:
                if cv_id > 0:
                    comp_box_hits[int(cv_id)].add(b_idx)

        for b_idx, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            box_area = max(1, (x2 - x1) * (y2 - y1))
            gt_in_box = int(gt_sem[y1:y2, x1:x2].sum())
            other_in_box = int(other_fg[y1:y2, x1:x2].sum())
            ign_in_box = int(ign_mask[y1:y2, x1:x2].sum())

            max_p_iou = 0.0
            max_p_cont = 0.0
            for j_idx, jbox in enumerate(boxes):
                if j_idx == b_idx:
                    continue
                max_p_iou = max(max_p_iou, compute_box_iou_xyxy(box, jbox))
                max_p_cont = max(max_p_cont, compute_box_containment(box, jbox))

            c_vals_b = [int(v) for v in np.unique(comp_labels[y1:y2, x1:x2]) if v > 0]
            exclusive_comp_px = 0
            shared_comp_flag = 0
            for cv_id in c_vals_b:
                if comp_box_hits[cv_id] == {b_idx}:
                    exclusive_comp_px += int((comp_labels == cv_id).sum())
                else:
                    shared_comp_flag = 1

            inst_rows.append(
                {
                    "instance_id": f"{img_id}__box_{b_idx:02d}",
                    "image_id": img_id,
                    "box_idx": b_idx,
                    "num_target_boxes": len(boxes),
                    "is_multi_target": int(len(boxes) >= 2),
                    "wnid": row["wnid"],
                    "class_id": cid,
                    "class_name": row["class_name"],
                    "width": w,
                    "height": h,
                    "image_path": row["image_path"],
                    "mask_path": row["mask_path"],
                    "bbox_xyxy_json": json.dumps(box),
                    "box_area_pixels": box_area,
                    "box_area_ratio": float(box_area / float(w * h)),
                    "gt_sem_img_pixels": gt_sem_img_px,
                    "gt_sem_in_box_pixels": gt_in_box,
                    "gt_fill_ratio_of_box": float(gt_in_box / float(box_area)),
                    "other_fg_in_box_pixels": other_in_box,
                    "other_fg_in_box_ratio": float(other_in_box / float(box_area)),
                    "ignore_in_box_pixels": ign_in_box,
                    "max_peer_box_iou": max_p_iou,
                    "max_peer_box_containment": max_p_cont,
                    "any_box_overlap": int(max_p_iou > 0.0),
                    "num_gt_comps_in_box": len(c_vals_b),
                    "shared_gt_comp_across_boxes": shared_comp_flag,
                    "exclusive_gt_comp_pixels": exclusive_comp_px,
                    "diff_small": int(row["diff_small"]),
                    "diff_large": int(row["diff_large"]),
                    "diff_multi_target": int(row["diff_multi_target"]),
                    "diff_multi_category": int(row["diff_multi_category"]),
                    "diff_touch_boundary": int(row["diff_touch_boundary"]),
                    "diff_similar_color": int(row["diff_similar_color"]),
                    "diff_camouflaged": int(row["diff_camouflaged"]),
                    "diff_cluttered_bg": int(row["diff_cluttered_bg"]),
                    "diff_thin_structure": int(row["diff_thin_structure"]),
                    "diff_fur_feather_fine": int(row["diff_fur_feather_fine"]),
                    "diff_partially_occluded": int(row["diff_partially_occluded"]),
                }
            )

    inst_df = pd.DataFrame(inst_rows)
    inst_df.to_csv(out_dir / "INSTANCE_MANIFEST.csv", index=False)
    print(
        f"Prepared IMAGE_COHORT={len(cohort_df)} images (multi={len(multi_df)}, single={len(chosen_single_df)}, "
        f"classes={cohort_df['wnid'].nunique()}) | INSTANCE_MANIFEST={len(inst_df)} instances"
    )


class HqSam2InstanceRunner:
    def __init__(self):
        sys.path.insert(0, str(ROOT_DIR / "repos/sam-hq/sam-hq2"))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        ckpt = ROOT_DIR / "checkpoints/sam2.1_hq_hiera_large.pt"
        cfg = "configs/sam2.1/sam2.1_hq_hiera_l.yaml"
        model = build_sam2(cfg, str(ckpt), device="cuda", mode="eval", apply_postprocessing=True)
        self.predictor = SAM2ImagePredictor(model)

    @torch.inference_mode()
    def predict_instances(
        self, img_rgb: np.ndarray, img_path: str, boxes: List[List[int]]
    ) -> Tuple[List[Dict[str, Any]], float]:
        t_img0 = time.perf_counter()
        results = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_enc0 = time.perf_counter()
            self.predictor.set_image(img_rgb)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            enc_ms = (time.perf_counter() - t_enc0) * 1000.0

            for box in boxes:
                t_b0 = time.perf_counter()
                masks, scores, low_res = self.predictor.predict(
                    box=np.array(box, dtype=np.float32),
                    multimask_output=False,
                    hq_token_only=False,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                box_ms = (time.perf_counter() - t_b0) * 1000.0
                m = (np.squeeze(masks) > 0.5).astype(bool)
                lr_t = torch.as_tensor(low_res)
                api_score = float(np.squeeze(scores))
                results.append(
                    {
                        "mask": m,
                        "enc_ms": enc_ms,
                        "box_decode_ms": box_ms,
                        "amortized_ms": enc_ms / max(1, len(boxes)) + box_ms,
                        "pred_conf_api": api_score,
                        "pred_iou_raw": api_score,
                        "pred_iou_calibrated": api_score,
                        "pred_obj_score_logit": np.nan,
                        "pred_stability_score": mask_stability_score(lr_t),
                        "pred_mean_fg_prob": mask_mean_fg_prob(lr_t),
                    }
                )
        total_ms = (time.perf_counter() - t_img0) * 1000.0
        return results, total_ms


class Sam31PvsInstanceRunner:
    def __init__(self):
        sys.path.insert(0, str(ROOT_DIR / "repos/sam3"))
        install_sam3_windows_shims()
        from sam3.model_builder import build_sam3_multiplex_video_predictor

        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        ckpt = ROOT_DIR / "checkpoints/sam3.1_multiplex.pt"
        bpe = ROOT_DIR / "repos/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
        self.predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=str(ckpt),
            bpe_path=str(bpe),
            use_fa3=False,
            use_rope_real=False,
            compile=False,
            async_loading_frames=False,
            default_output_prob_thresh=0.5,
        )
        _orig_init_state = self.predictor.model.init_state

        def _compat_init_state(*args, **kwargs):
            kwargs.pop("offload_state_to_cpu", None)
            return _orig_init_state(*args, **kwargs)

        self.predictor.model.init_state = _compat_init_state

        self._hook_last: Dict[str, Any] = {}

        def _dec_hook(mod, inp, out):
            # Capture (low_res_multimasks, iou_pred, sam_tokens, object_score_logits)
            if isinstance(out, tuple) and len(out) >= 4:
                self._hook_last = {
                    "low_res": out[0].detach(),
                    "iou_pred": out[1].detach(),
                    "obj_logit": out[3].detach(),
                }
            elif isinstance(out, dict):
                self._hook_last = {
                    "low_res": out["masks"].detach(),
                    "iou_pred": out["iou_pred"].detach(),
                    "obj_logit": out["object_score_logits"].detach(),
                }

        self.predictor.model.tracker.interactive_sam_mask_decoder.register_forward_hook(_dec_hook)

    @torch.inference_mode()
    def predict_instances(
        self, img_rgb: np.ndarray, img_path: str, boxes: List[List[int]]
    ) -> Tuple[List[Dict[str, Any]], float]:
        h, w = img_rgb.shape[:2]
        t_img0 = time.perf_counter()
        results = []

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_s0 = time.perf_counter()
        resp = self.predictor.handle_request({"type": "start_session", "resource_path": img_path})
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sess_ms = (time.perf_counter() - t_s0) * 1000.0
        sid = resp["session_id"]

        try:
            for b_idx, box in enumerate(boxes):
                if b_idx > 0:
                    self.predictor.handle_request({"type": "reset_session", "session_id": sid})
                st = self.predictor._all_inference_states[sid]["state"]
                if 0 not in st["cached_frame_outputs"]:
                    st["cached_frame_outputs"][0] = {}

                x1, y1, x2, y2 = box
                p1 = [max(0.0, min(1.0, x1 / float(w))), max(0.0, min(1.0, y1 / float(h)))]
                p2 = [max(0.0, min(1.0, x2 / float(w))), max(0.0, min(1.0, y2 / float(h)))]
                self._hook_last = {}

                t_b0 = time.perf_counter()
                out_resp = self.predictor.handle_request(
                    {
                        "type": "add_prompt",
                        "session_id": sid,
                        "frame_index": 0,
                        "points": [p1, p2],
                        "point_labels": [2, 3],
                        "obj_id": 1,
                        "rel_coordinates": True,
                    }
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                box_ms = (time.perf_counter() - t_b0) * 1000.0

                out = out_resp["outputs"]
                cm_np = out["out_binary_masks"]
                cs_np = out["out_probs"]
                if len(cm_np) > 0:
                    m = cm_np[0].astype(bool)
                    api_score = float(cs_np[0])
                else:
                    m = np.zeros((h, w), dtype=bool)
                    api_score = 0.0

                if self._hook_last:
                    iou_raw = float(self._hook_last["iou_pred"].squeeze().float().item())
                    iou_sig = float(torch.sigmoid(self._hook_last["iou_pred"].squeeze().float()).item())
                    obj_log = float(self._hook_last["obj_logit"].squeeze().float().item())
                    stab = mask_stability_score(self._hook_last["low_res"])
                    mfg = mask_mean_fg_prob(self._hook_last["low_res"])
                else:
                    iou_raw, iou_sig, obj_log, stab, mfg = np.nan, np.nan, np.nan, 0.0, 0.0

                results.append(
                    {
                        "mask": m,
                        "enc_ms": sess_ms if b_idx == 0 else 0.0,
                        "box_decode_ms": box_ms,
                        "amortized_ms": sess_ms / max(1, len(boxes)) + box_ms,
                        "pred_conf_api": api_score,
                        "pred_iou_raw": iou_raw,
                        "pred_iou_calibrated": iou_sig,
                        "pred_obj_score_logit": obj_log,
                        "pred_stability_score": stab,
                        "pred_mean_fg_prob": mfg,
                    }
                )
        finally:
            self.predictor.handle_request({"type": "close_session", "session_id": sid, "run_gc_collect": False})

        total_ms = (time.perf_counter() - t_img0) * 1000.0
        return results, total_ms


def run_inference(model_tag: str, seed: int = 42, limit: int = None) -> None:
    set_deterministic_seed(seed)
    base_dir = ROOT_DIR / "outputs" / "instance_eval"
    cohort_df = pd.read_csv(base_dir / "IMAGE_COHORT.csv")
    if limit is not None:
        cohort_df = cohort_df.iloc[:limit].copy()

    masks_dir = base_dir / "masks" / model_tag
    fg_dir = base_dir / "foregrounds" / model_tag
    masks_dir.mkdir(parents=True, exist_ok=True)
    fg_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    if model_tag == "hq_sam2":
        runner = HqSam2InstanceRunner()
    elif model_tag == "sam3_1_pvs":
        runner = Sam31PvsInstanceRunner()
    else:
        raise ValueError(f"Unsupported instance verification model: {model_tag}")
    load_time_s = time.perf_counter() - t_load0

    # Warm up once on first image
    if len(cohort_df) > 0:
        row0 = cohort_df.iloc[0]
        with Image.open(row0["image_path"]) as im0:
            rgb0 = np.array(im0.convert("RGB"))
        _ = runner.predict_instances(rgb0, str(row0["image_path"]), json.loads(row0["boxes_xyxy_json"])[:1])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

    records = []
    t_all0 = time.perf_counter()
    for img_i, (_, row) in enumerate(cohort_df.iterrows(), start=1):
        img_id = str(row["image_id"])
        img_path = str(row["image_path"])
        boxes = json.loads(row["boxes_xyxy_json"])
        with Image.open(img_path) as ip:
            img_rgb = np.array(ip.convert("RGB"))
        h, w = img_rgb.shape[:2]

        inst_outs, img_total_ms = runner.predict_instances(img_rgb, img_path, boxes)
        cur_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024.0**2) if torch.cuda.is_available() else 0.0
        )

        for b_idx, (box, res) in enumerate(zip(boxes, inst_outs)):
            inst_id = f"{img_id}__box_{b_idx:02d}"
            m_bool = res["mask"].astype(bool)
            assert m_bool.shape == (h, w), f"Shape mismatch {m_bool.shape} != {(h, w)}"

            mask_path = masks_dir / f"{inst_id}.png"
            fg_path = fg_dir / f"{inst_id}.png"
            cv2.imwrite(str(mask_path), m_bool.astype(np.uint8))

            fg_rgb = np.zeros_like(img_rgb, dtype=np.uint8)
            fg_rgb[m_bool] = img_rgb[m_bool]
            cv2.imwrite(str(fg_path), cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2BGR))

            records.append(
                {
                    "model_tag": model_tag,
                    "instance_id": inst_id,
                    "image_id": img_id,
                    "box_idx": b_idx,
                    "num_target_boxes": len(boxes),
                    "wnid": row["wnid"],
                    "class_id": int(row["class_id"]),
                    "class_name": row["class_name"],
                    "pred_area_pixels": int(m_bool.sum()),
                    "img_total_time_ms": img_total_ms,
                    "box_decode_ms": res["box_decode_ms"],
                    "amortized_instance_ms": img_total_ms / max(1, len(boxes)),
                    "peak_vram_mb_cum": cur_vram_mb,
                    "pred_conf_api": res["pred_conf_api"],
                    "pred_iou_raw": res["pred_iou_raw"],
                    "pred_iou_calibrated": res["pred_iou_calibrated"],
                    "pred_obj_score_logit": res["pred_obj_score_logit"],
                    "pred_stability_score": res["pred_stability_score"],
                    "pred_mean_fg_prob": res["pred_mean_fg_prob"],
                    "mask_saved_path": str(mask_path),
                    "fg_saved_path": str(fg_path),
                }
            )

        if img_i % 100 == 0 or img_i == len(cohort_df):
            elapsed = time.perf_counter() - t_all0
            print(
                f"[{model_tag}] {img_i}/{len(cohort_df)} images | {len(records)} instances | "
                f"elapsed={elapsed:.1f}s | peak_vram={cur_vram_mb:.1f}MB",
                flush=True,
            )

    run_df = pd.DataFrame(records)
    run_df.to_csv(base_dir / f"{model_tag}_instance_run.csv", index=False)
    meta = {
        "model_tag": model_tag,
        "num_images": len(cohort_df),
        "num_instances": len(run_df),
        "load_time_s": load_time_s,
        "total_wall_time_s": time.perf_counter() - t_all0,
        "mean_image_time_ms": float(run_df.drop_duplicates("image_id")["img_total_time_ms"].mean()),
        "mean_amortized_instance_ms": float(run_df["amortized_instance_ms"].mean()),
        "mean_box_decode_ms": float(run_df["box_decode_ms"].mean()),
        "peak_vram_mb": float(run_df["peak_vram_mb_cum"].max()),
        "seed": seed,
    }
    (base_dir / f"{model_tag}_instance_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{model_tag}] FINISHED: {json.dumps(meta)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["prepare", "infer"])
    parser.add_argument("--model", choices=["hq_sam2", "sam3_1_pvs"])
    parser.add_argument("--single-count", type=int, default=424)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.phase == "prepare":
        prepare_instance_cohort(seed=args.seed, single_target_count=args.single_count)
    elif args.phase == "infer":
        if not args.model:
            raise ValueError("--model is required for --phase infer")
        run_inference(args.model, seed=args.seed, limit=args.limit)


if __name__ == "__main__":
    main()
