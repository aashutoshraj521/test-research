"""Isolated subprocess inference runner for each segmentation model in the ImageNet foreground extraction benchmark."""

import argparse
import importlib.machinery
import json
import os
import random
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import cv2
import numpy as np
import pandas as pd
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parent.parent


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        cv2.setRNGSeed(seed)
    except Exception:
        pass


def compute_box_iou_xyxy(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def mask_tight_xyxy(mask: np.ndarray) -> List[float]:
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def select_best_candidate_by_score_and_box(
    masks_list: np.ndarray,
    scores: np.ndarray,
    prompt_box_xyxy: List[float],
    det_boxes_xyxy: np.ndarray = None,
) -> Tuple[np.ndarray, float]:
    """Select single candidate mask maximizing predicted score weighted by spatial overlap with prompt box."""
    n = len(scores)
    if n == 0:
        raise ValueError("Empty candidate list")
    if n == 1:
        return masks_list[0].astype(bool), float(scores[0])

    best_idx = 0
    best_val = -1.0
    for i in range(n):
        cand_box = (
            det_boxes_xyxy[i].tolist()
            if det_boxes_xyxy is not None
            else mask_tight_xyxy(masks_list[i])
        )
        biou = compute_box_iou_xyxy(cand_box, prompt_box_xyxy)
        val = float(scores[i]) * (0.1 + biou)
        if val > best_val:
            best_val = val
            best_idx = i
    return masks_list[best_idx].astype(bool), float(scores[best_idx])


def install_efficientvit_windows_shims() -> None:
    """Provide pure-PyTorch / no-op shims for optional ONNX export and Triton RMSNorm on Windows."""
    try:
        import onnx  # noqa: F401
        import onnxsim  # noqa: F401
    except ImportError:
        exp_mod = types.ModuleType("efficientvit.apps.utils.export")
        exp_mod.__spec__ = importlib.machinery.ModuleSpec("efficientvit.apps.utils.export", None)
        exp_mod.__all__ = ["export_onnx"]
        exp_mod.export_onnx = None
        sys.modules["efficientvit.apps.utils.export"] = exp_mod

    try:
        import triton  # noqa: F401
    except ImportError:
        rms_mod = types.ModuleType("efficientvit.models.nn.triton_rms_norm")
        rms_mod.__spec__ = importlib.machinery.ModuleSpec("efficientvit.models.nn.triton_rms_norm", None)
        rms_mod.__all__ = ["TritonRMSNorm2dFunc"]

        class TritonRMSNorm2dFunc:
            @staticmethod
            def apply(x, weight, bias, eps):
                xf = x.float()
                rrms = torch.rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + eps)
                y = xf * rrms * weight.float().view(1, -1, 1, 1)
                if bias is not None:
                    y = y + bias.float().view(1, -1, 1, 1)
                return y.to(x.dtype)

        rms_mod.TritonRMSNorm2dFunc = TritonRMSNorm2dFunc
        sys.modules["efficientvit.models.nn.triton_rms_norm"] = rms_mod


def install_sam3_windows_shims() -> None:
    """Provide exact OpenCV/CPU fallbacks for SAM 3 post-processing when Triton is absent on Windows."""
    try:
        import triton  # noqa: F401
        return
    except ImportError:
        pass

    edt_mod = types.ModuleType("sam3.model.edt")
    edt_mod.__spec__ = importlib.machinery.ModuleSpec("sam3.model.edt", None)

    def edt_triton(data: torch.Tensor) -> torch.Tensor:
        out = []
        arr = (data > 0).detach().cpu().numpy().astype(np.uint8)
        for b in range(arr.shape[0]):
            dt = cv2.distanceTransform(arr[b], cv2.DIST_L2, 0)
            out.append(torch.from_numpy(dt))
        return torch.stack(out, dim=0).to(data.device, dtype=torch.float32)

    edt_mod.edt_triton = edt_triton
    sys.modules["sam3.model.edt"] = edt_mod

    triton_pkg = types.ModuleType("sam3.perflib.triton")
    triton_pkg.__spec__ = importlib.machinery.ModuleSpec("sam3.perflib.triton", None, is_package=True)
    triton_pkg.__path__ = []
    sys.modules["sam3.perflib.triton"] = triton_pkg

    import sam3.perflib.connected_components as _cc

    cc_mod = types.ModuleType("sam3.perflib.triton.connected_components")
    cc_mod.__spec__ = importlib.machinery.ModuleSpec("sam3.perflib.triton.connected_components", None)
    cc_mod.connected_components_triton = _cc.connected_components_cpu
    sys.modules["sam3.perflib.triton.connected_components"] = cc_mod

    import sam3.perflib.nms as _nms

    nms_mod = types.ModuleType("sam3.perflib.triton.nms")
    nms_mod.__spec__ = importlib.machinery.ModuleSpec("sam3.perflib.triton.nms", None)
    nms_mod.nms_triton = _nms.generic_nms_cpu
    sys.modules["sam3.perflib.triton.nms"] = nms_mod


class BaseRunner:
    checkpoint_path: str = ""
    repo_url: str = ""
    prompt_config: str = ""
    input_resolution: str = ""
    mask_selection_rule: str = ""
    mask_threshold_rule: str = ""
    device_name: str = "cpu"

    def predict_image(
        self, img_rgb: np.ndarray, img_path: str, boxes_xyxy: List[List[int]]
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        raise NotImplementedError


class GrabCutRunner(BaseRunner):
    def __init__(self, iter_count: int = 5):
        self.iter_count = iter_count
        self.checkpoint_path = "N/A (OpenCV GrabCut)"
        self.repo_url = "https://github.com/opencv/opencv"
        self.prompt_config = f"cv2.GC_INIT_WITH_RECT, iterCount={iter_count}"
        self.input_resolution = "Original resolution (no resize)"
        self.mask_selection_rule = "Deterministic GMM foreground labels (GC_FGD | GC_PR_FGD)"
        self.mask_threshold_rule = "Binary label in {cv2.GC_FGD, cv2.GC_PR_FGD}"
        self.device_name = "CPU"

    def predict_image(self, img_rgb: np.ndarray, img_path: str, boxes_xyxy: List[List[int]]):
        h, w = img_rgb.shape[:2]
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        combined = np.zeros((h, w), dtype=bool)
        had_error = False
        err_msgs = []
        n_ok = 0

        for x1, y1, x2, y2 in boxes_xyxy:
            bw, bh = int(x2 - x1), int(y2 - y1)
            if bw <= 1 or bh <= 1:
                had_error = True
                err_msgs.append("degenerate_box")
                continue
            gc_mask = np.zeros((h, w), dtype=np.uint8)
            bgd_model = np.zeros((1, 65), dtype=np.float64)
            fgd_model = np.zeros((1, 65), dtype=np.float64)
            try:
                cv2.grabCut(
                    img_bgr,
                    gc_mask,
                    (int(x1), int(y1), bw, bh),
                    bgd_model,
                    fgd_model,
                    self.iter_count,
                    cv2.GC_INIT_WITH_RECT,
                )
                box_mask = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
                combined |= box_mask
                n_ok += 1
            except cv2.error as exc:
                had_error = True
                err_msgs.append(str(exc).splitlines()[0][:120])

        return combined, {
            "num_selected_masks": n_ok,
            "candidate_scores": [],
            "had_error": had_error,
            "error_msg": "; ".join(err_msgs),
        }


class Sam1FamilyRunner(BaseRunner):
    def __init__(self, variant: str):
        self.variant = variant
        if variant == "sam_vit_h":
            sys.path.insert(0, str(ROOT_DIR / "repos/segment-anything"))
            ckpt = ROOT_DIR / "checkpoints/sam_vit_h_4b8939.pth"
            self.repo_url = "https://github.com/facebookresearch/segment-anything"
            self.prompt_config = "Box prompt [x1,y1,x2,y2], multimask_output=False"
            self.mask_selection_rule = "Single unambiguous mask output (multimask_output=False)"
        elif variant == "hq_sam":
            sys.path.insert(0, str(ROOT_DIR / "repos/sam-hq"))
            ckpt = ROOT_DIR / "checkpoints/sam_hq_vit_h.pth"
            self.repo_url = "https://github.com/SysCV/sam-hq"
            self.prompt_config = "Box prompt [x1,y1,x2,y2], multimask_output=False, hq_token_only=False"
            self.mask_selection_rule = "Single HQ-fused mask output (multimask_output=False, hq_token_only=False)"
        else:
            raise ValueError(variant)

        from segment_anything import SamPredictor, sam_model_registry

        self.checkpoint_path = str(ckpt)
        self.input_resolution = "Longest side resized to 1024 (padded 1024x1024)"
        self.mask_threshold_rule = "Logits > 0.0"
        self.device_name = torch.cuda.get_device_name(0)
        model = sam_model_registry["vit_h"](checkpoint=str(ckpt)).cuda().eval()
        self.predictor = SamPredictor(model)

    @torch.inference_mode()
    def predict_image(self, img_rgb: np.ndarray, img_path: str, boxes_xyxy: List[List[int]]):
        h, w = img_rgb.shape[:2]
        self.predictor.set_image(img_rgb)
        combined = np.zeros((h, w), dtype=bool)
        scores_out = []
        for box in boxes_xyxy:
            kwargs = {"box": np.array(box, dtype=np.float32), "multimask_output": False}
            if self.variant == "hq_sam":
                kwargs["hq_token_only"] = False
            masks, scores, _ = self.predictor.predict(**kwargs)
            m = np.squeeze(masks).astype(bool)
            combined |= m
            scores_out.append(float(np.squeeze(scores)))
        return combined, {
            "num_selected_masks": len(scores_out),
            "candidate_scores": scores_out,
            "had_error": False,
            "error_msg": "",
        }


class Sam2FamilyRunner(BaseRunner):
    def __init__(self, variant: str):
        self.variant = variant
        if variant == "sam2_large":
            sys.path.insert(0, str(ROOT_DIR / "repos/sam2"))
            cfg = "configs/sam2/sam2_hiera_l.yaml"
            ckpt = ROOT_DIR / "checkpoints/sam2_hiera_large.pt"
            self.repo_url = "https://github.com/facebookresearch/sam2"
            self.prompt_config = "Box prompt [x1,y1,x2,y2], multimask_output=False, dynamic_multimask_via_stability=True, bfloat16"
            self.mask_selection_rule = "Single mask with stability fallback (dynamic_multimask_via_stability=True)"
        elif variant == "sam2_1_large":
            sys.path.insert(0, str(ROOT_DIR / "repos/sam2"))
            cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
            ckpt = ROOT_DIR / "checkpoints/sam2.1_hiera_large.pt"
            self.repo_url = "https://github.com/facebookresearch/sam2"
            self.prompt_config = "Box prompt [x1,y1,x2,y2], multimask_output=False, dynamic_multimask_via_stability=True, bfloat16"
            self.mask_selection_rule = "Single mask with stability fallback (dynamic_multimask_via_stability=True)"
        elif variant == "hq_sam2":
            sys.path.insert(0, str(ROOT_DIR / "repos/sam-hq/sam-hq2"))
            cfg = "configs/sam2.1/sam2.1_hq_hiera_l.yaml"
            ckpt = ROOT_DIR / "checkpoints/sam2.1_hq_hiera_large.pt"
            self.repo_url = "https://github.com/SysCV/sam-hq/tree/main/sam-hq2"
            self.prompt_config = "Box prompt [x1,y1,x2,y2], multimask_output=False, hq_token_only=False, bfloat16"
            self.mask_selection_rule = "Single HQ2-fused mask output (multimask_output=False, hq_token_only=False)"
        else:
            raise ValueError(variant)

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.checkpoint_path = str(ckpt)
        self.input_resolution = "1024x1024 (SAM2Transforms)"
        self.mask_threshold_rule = "Logits > 0.0 (float mask > 0.5)"
        self.device_name = torch.cuda.get_device_name(0)
        model = build_sam2(cfg, str(ckpt), device="cuda", mode="eval", apply_postprocessing=True)
        self.predictor = SAM2ImagePredictor(model)

    @torch.inference_mode()
    def predict_image(self, img_rgb: np.ndarray, img_path: str, boxes_xyxy: List[List[int]]):
        h, w = img_rgb.shape[:2]
        combined = np.zeros((h, w), dtype=bool)
        scores_out = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.predictor.set_image(img_rgb)
            for box in boxes_xyxy:
                kwargs = {"box": np.array(box, dtype=np.float32), "multimask_output": False}
                if self.variant == "hq_sam2":
                    kwargs["hq_token_only"] = False
                masks, scores, _ = self.predictor.predict(**kwargs)
                m = np.squeeze(masks) > 0.5
                combined |= m
                scores_out.append(float(np.squeeze(scores)))
        return combined, {
            "num_selected_masks": len(scores_out),
            "candidate_scores": scores_out,
            "had_error": False,
            "error_msg": "",
        }


class EfficientViTSamRunner(BaseRunner):
    def __init__(self):
        install_efficientvit_windows_shims()
        sys.path.insert(0, str(ROOT_DIR / "repos/segment-anything"))
        sys.path.insert(0, str(ROOT_DIR / "repos/efficientvit"))

        from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model

        ckpt = ROOT_DIR / "checkpoints/efficientvit_sam_xl1.pt"
        self.checkpoint_path = str(ckpt)
        self.repo_url = "https://github.com/mit-han-lab/efficientvit"
        self.prompt_config = "Box prompt [x1,y1,x2,y2], multimask_output=True"
        self.input_resolution = "Longest side resized to 1024 (padded 1024x1024)"
        self.mask_selection_rule = "Highest predicted IoU among 3 candidates (argmax(iou_predictions))"
        self.mask_threshold_rule = "Logits > 0.0"
        self.device_name = torch.cuda.get_device_name(0)

        model = create_efficientvit_sam_model(
            "efficientvit-sam-xl1", pretrained=True, weight_url=str(ckpt)
        ).cuda().eval()
        self.predictor = EfficientViTSamPredictor(model)

    @torch.inference_mode()
    def predict_image(self, img_rgb: np.ndarray, img_path: str, boxes_xyxy: List[List[int]]):
        h, w = img_rgb.shape[:2]
        self.predictor.set_image(img_rgb)
        combined = np.zeros((h, w), dtype=bool)
        scores_out = []
        for box in boxes_xyxy:
            masks, scores, _ = self.predictor.predict(
                box=np.array(box, dtype=np.float32), multimask_output=True
            )
            best_idx = int(np.argmax(scores))
            combined |= masks[best_idx].astype(bool)
            scores_out.append(float(scores[best_idx]))
        return combined, {
            "num_selected_masks": len(scores_out),
            "candidate_scores": scores_out,
            "had_error": False,
            "error_msg": "",
        }


class Sam3ImageRunner(BaseRunner):
    def __init__(self, mode: str, pcs_conf: float = 0.5):
        sys.path.insert(0, str(ROOT_DIR / "repos/sam3"))
        install_sam3_windows_shims()

        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.mode = mode
        ckpt = ROOT_DIR / "checkpoints/sam3.pt"
        bpe = ROOT_DIR / "repos/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
        self.checkpoint_path = str(ckpt)
        self.repo_url = "https://github.com/facebookresearch/sam3"
        self.input_resolution = "1008x1008 (Sam3Processor)"
        self.device_name = torch.cuda.get_device_name(0)

        self.model = build_sam3_image_model(
            bpe_path=str(bpe),
            device="cuda",
            eval_mode=True,
            checkpoint_path=str(ckpt),
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=(mode == "pvs"),
            compile=False,
        )
        self.processor = Sam3Processor(
            self.model, resolution=1008, device="cuda", confidence_threshold=pcs_conf
        )

        if mode == "pvs":
            self.prompt_config = "PVS interactive box [x1,y1,x2,y2] via predict_inst(multimask_output=False), bfloat16"
            self.mask_selection_rule = "Single PVS instance mask (multimask_output=False)"
            self.mask_threshold_rule = "Logits > 0.0"
        else:
            self.prompt_config = f"PCS geometric box prompt [cx,cy,w,h] norm with 'visual' token, conf>={pcs_conf}, bfloat16"
            self.mask_selection_rule = "Top candidate by score * (0.1 + box_IoU(pred_box, prompt_box))"
            self.mask_threshold_rule = f"Sigmoid probability > 0.5 (presence*logit > {pcs_conf})"

    @torch.inference_mode()
    def predict_image(self, img_rgb: np.ndarray, img_path: str, boxes_xyxy: List[List[int]]):
        h, w = img_rgb.shape[:2]
        pil_img = Image.fromarray(img_rgb)
        combined = np.zeros((h, w), dtype=bool)
        scores_out = []
        n_selected = 0

        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.processor.set_image(pil_img)
            for box in boxes_xyxy:
                if self.mode == "pvs":
                    masks, scores, _ = self.model.predict_inst(
                        state,
                        point_coords=None,
                        point_labels=None,
                        box=np.array(box, dtype=np.float32)[None, :],
                        multimask_output=False,
                    )
                    m = np.squeeze(masks) > 0.5
                    combined |= m
                    scores_out.append(float(np.squeeze(scores)))
                    n_selected += 1
                else:
                    self.processor.reset_all_prompts(state)
                    x1, y1, x2, y2 = box
                    cx = max(0.0, min(1.0, (x1 + x2) / (2.0 * w)))
                    cy = max(0.0, min(1.0, (y1 + y2) / (2.0 * h)))
                    bw = max(1e-5, min(1.0, (x2 - x1) / float(w)))
                    bh = max(1e-5, min(1.0, (y2 - y1) / float(h)))
                    out = self.processor.add_geometric_prompt(
                        box=[cx, cy, bw, bh], label=True, state=state
                    )
                    cand_masks = out["masks"]
                    cand_scores = out["scores"]
                    cand_boxes = out["boxes"]
                    if cand_masks.shape[0] > 0:
                        cm_np = cand_masks.squeeze(1).detach().cpu().numpy().astype(bool)
                        cs_np = cand_scores.detach().float().cpu().numpy()
                        cb_np = cand_boxes.detach().float().cpu().numpy()
                        sel_mask, sel_score = select_best_candidate_by_score_and_box(
                            cm_np, cs_np, box, cb_np
                        )
                        combined |= sel_mask
                        scores_out.append(sel_score)
                        n_selected += 1
                    else:
                        scores_out.append(0.0)

        return combined, {
            "num_selected_masks": n_selected,
            "candidate_scores": scores_out,
            "had_error": False,
            "error_msg": "",
        }


class Sam31Runner(BaseRunner):
    def __init__(self, mode: str = "pcs", det_thresh: float = 0.4):
        sys.path.insert(0, str(ROOT_DIR / "repos/sam3"))
        install_sam3_windows_shims()

        from sam3.model_builder import build_sam3_multiplex_video_predictor

        self.mode = mode
        ckpt = ROOT_DIR / "checkpoints/sam3.1_multiplex.pt"
        bpe = ROOT_DIR / "repos/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
        self.checkpoint_path = str(ckpt)
        self.repo_url = "https://github.com/facebookresearch/sam3"
        self.input_resolution = "1008x1008 (Sam3MultiplexVideoPredictor)"
        self.device_name = torch.cuda.get_device_name(0)

        self.predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=str(ckpt),
            bpe_path=str(bpe),
            use_fa3=False,
            use_rope_real=False,
            compile=False,
            async_loading_frames=False,
            default_output_prob_thresh=0.5,
        )
        # Allow configuring detector score threshold cleanly if needed (default in builder is 0.4)
        self.predictor.model.score_threshold_detection = det_thresh

        # Upstream Sam3BasePredictor.start_session passes offload_state_to_cpu, which
        # Sam3MultiplexTrackingWithInteractivity.init_state omits in some commits.
        _orig_init_state = self.predictor.model.init_state

        def _compat_init_state(*args, **kwargs):
            kwargs.pop("offload_state_to_cpu", None)
            return _orig_init_state(*args, **kwargs)

        self.predictor.model.init_state = _compat_init_state

        if mode == "pcs":
            self.prompt_config = f"Sam3MultiplexVideoPredictor add_prompt(bounding_boxes=[xmin,ymin,w,h] norm), det>={det_thresh}, use_fa3=False, bfloat16"
            self.mask_selection_rule = "Top candidate by out_probs * (0.1 + box_IoU(mask_bbox, prompt_box))"
            self.mask_threshold_rule = "default_output_prob_thresh=0.5"
        else:
            self.prompt_config = "Sam3MultiplexVideoPredictor tracker add_prompt(points=[[x1,y1],[x2,y2]] norm, point_labels=[2,3]), use_fa3=False, bfloat16"
            self.mask_selection_rule = "Tracker output for obj_id per box"
            self.mask_threshold_rule = "Logits > 0.0"

    @torch.inference_mode()
    def predict_image(self, img_rgb: np.ndarray, img_path: str, boxes_xyxy: List[List[int]]):
        h, w = img_rgb.shape[:2]
        combined = np.zeros((h, w), dtype=bool)
        scores_out = []
        n_selected = 0

        resp = self.predictor.handle_request(
            {"type": "start_session", "resource_path": img_path}
        )
        sid = resp["session_id"]
        try:
            for idx, box in enumerate(boxes_xyxy):
                x1, y1, x2, y2 = box
                if self.mode == "pcs":
                    nx = max(0.0, min(1.0, x1 / float(w)))
                    ny = max(0.0, min(1.0, y1 / float(h)))
                    nw = max(1e-5, min(1.0 - nx, (x2 - x1) / float(w)))
                    nh = max(1e-5, min(1.0 - ny, (y2 - y1) / float(h)))
                    out_resp = self.predictor.handle_request(
                        {
                            "type": "add_prompt",
                            "session_id": sid,
                            "frame_index": 0,
                            "bounding_boxes": [[nx, ny, nw, nh]],
                            "bounding_box_labels": [1],
                            "rel_coordinates": True,
                        }
                    )
                    out = out_resp["outputs"]
                    cm_np = out["out_binary_masks"]
                    cs_np = out["out_probs"]
                    if len(cm_np) > 0:
                        sel_mask, sel_score = select_best_candidate_by_score_and_box(
                            cm_np.astype(bool), cs_np, box, det_boxes_xyxy=None
                        )
                        combined |= sel_mask
                        scores_out.append(sel_score)
                        n_selected += 1
                    else:
                        scores_out.append(0.0)
                else:
                    if idx > 0:
                        self.predictor.handle_request({"type": "reset_session", "session_id": sid})
                    # Initialize cached_frame_outputs[0] so _build_sam2_output returns the PVS tracker mask
                    # when running SAM 3.1 PVS without a prior detector pass.
                    st = self.predictor._all_inference_states[sid]["state"]
                    if 0 not in st["cached_frame_outputs"]:
                        st["cached_frame_outputs"][0] = {}
                    p1 = [max(0.0, min(1.0, x1 / float(w))), max(0.0, min(1.0, y1 / float(h)))]
                    p2 = [max(0.0, min(1.0, x2 / float(w))), max(0.0, min(1.0, y2 / float(h)))]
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
                    out = out_resp["outputs"]
                    cm_np = out["out_binary_masks"]
                    cs_np = out["out_probs"]
                    if len(cm_np) > 0:
                        combined |= cm_np[0].astype(bool)
                        scores_out.append(float(cs_np[0]))
                        n_selected += 1
                    else:
                        scores_out.append(0.0)
        finally:
            self.predictor.handle_request(
                {"type": "close_session", "session_id": sid, "run_gc_collect": False}
            )

        return combined, {
            "num_selected_masks": n_selected,
            "candidate_scores": scores_out,
            "had_error": False,
            "error_msg": "",
        }


def build_runner(args: argparse.Namespace) -> BaseRunner:
    m = args.model
    if m == "grabcut":
        return GrabCutRunner()
    if m in ("sam_vit_h", "hq_sam"):
        return Sam1FamilyRunner(m)
    if m in ("sam2_large", "sam2_1_large", "hq_sam2"):
        return Sam2FamilyRunner(m)
    if m == "efficientvit_sam_xl1":
        return EfficientViTSamRunner()
    if m == "sam3_pvs":
        return Sam3ImageRunner("pvs", pcs_conf=args.sam3_pcs_conf)
    if m == "sam3_pcs":
        return Sam3ImageRunner("pcs", pcs_conf=args.sam3_pcs_conf)
    if m == "sam3_1":
        return Sam31Runner("pcs", det_thresh=args.sam31_det_thresh)
    if m == "sam3_1_pvs":
        return Sam31Runner("pvs", det_thresh=args.sam31_det_thresh)
    raise ValueError(f"Unknown model: {m}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "grabcut",
            "sam_vit_h",
            "hq_sam",
            "sam2_large",
            "sam2_1_large",
            "hq_sam2",
            "efficientvit_sam_xl1",
            "sam3_pvs",
            "sam3_pcs",
            "sam3_1",
            "sam3_1_pvs",
        ],
    )
    parser.add_argument("--manifest", type=Path, default=Path("EVALUATION_MANIFEST.csv"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--tag", type=str, default=None, help="Optional output folder tag override")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sam3-pcs-conf", type=float, default=0.5)
    parser.add_argument("--sam31-det-thresh", type=float, default=0.4)
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    model_tag = args.tag or args.model
    masks_dir = args.output_root / "masks" / model_tag
    fg_dir = args.output_root / "foregrounds" / model_tag
    pred_dir = args.output_root / "predictions"
    masks_dir.mkdir(parents=True, exist_ok=True)
    fg_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.manifest)
    if args.limit is not None:
        df = df.iloc[: args.limit].copy()

    t_load0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    runner = build_runner(args)
    load_time_s = time.perf_counter() - t_load0
    load_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0**2) if torch.cuda.is_available() else 0.0
    )

    # Warm up model once on first image without timing skew or output write
    if len(df) > 0 and torch.cuda.is_available():
        row0 = df.iloc[0]
        with Image.open(row0["image_path"]) as im0:
            rgb0 = np.array(im0.convert("RGB"))
        boxes0 = json.loads(row0["boxes_xyxy_json"])
        _ = runner.predict_image(rgb0, str(row0["image_path"]), boxes0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    run_records = []
    t_total0 = time.perf_counter()

    for idx, row in df.iterrows():
        img_id = str(row["image_id"])
        img_path = str(row["image_path"])
        boxes = json.loads(row["boxes_xyxy_json"])

        with Image.open(img_path) as im_pil:
            img_rgb = np.array(im_pil.convert("RGB"))
        h, w = img_rgb.shape[:2]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            pred_mask, info = runner.predict_image(img_rgb, img_path, boxes)
        except Exception as exc:
            pred_mask = np.zeros((h, w), dtype=bool)
            info = {
                "num_selected_masks": 0,
                "candidate_scores": [],
                "had_error": True,
                "error_msg": f"{type(exc).__name__}: {str(exc)[:200]}",
            }
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        cur_peak_mb = (
            torch.cuda.max_memory_allocated() / (1024.0**2) if torch.cuda.is_available() else 0.0
        )

        pred_mask = pred_mask.astype(bool)
        assert pred_mask.shape == (h, w), f"Shape mismatch {pred_mask.shape} != {(h, w)}"

        # Save lossless binary PNG mask with pixel value Foreground=1, Background=0
        mask_u8 = pred_mask.astype(np.uint8)
        mask_out_path = masks_dir / f"{img_id}.png"
        cv2.imwrite(str(mask_out_path), mask_u8)

        # Preserve exact original RGB foreground pixel values; background = 0
        fg_rgb = np.zeros_like(img_rgb, dtype=np.uint8)
        fg_rgb[pred_mask] = img_rgb[pred_mask]
        fg_out_path = fg_dir / f"{img_id}.png"
        cv2.imwrite(str(fg_out_path), cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2BGR))

        run_records.append(
            {
                "image_id": img_id,
                "wnid": row["wnid"],
                "class_id": int(row["class_id"]),
                "num_boxes": int(row["num_target_boxes"]),
                "inference_time_ms": dt_ms,
                "peak_vram_mb_cum": cur_peak_mb,
                "pred_area_pixels": int(pred_mask.sum()),
                "num_selected_masks": int(info["num_selected_masks"]),
                "candidate_scores_json": json.dumps(info["candidate_scores"]),
                "had_error": int(bool(info["had_error"])),
                "error_msg": str(info["error_msg"]),
                "mask_saved_path": str(mask_out_path),
                "fg_saved_path": str(fg_out_path),
            }
        )

        if (len(run_records) % 100 == 0) or (len(run_records) == len(df)):
            mean_ms = sum(r["inference_time_ms"] for r in run_records) / len(run_records)
            print(
                f"[{model_tag}] {len(run_records)}/{len(df)} | avg {mean_ms:.1f} ms/img | peak VRAM {cur_peak_mb:.1f} MB",
                flush=True,
            )

    total_time_s = time.perf_counter() - t_total0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0**2) if torch.cuda.is_available() else 0.0
    )

    run_df = pd.DataFrame(run_records)
    run_csv_path = pred_dir / f"{model_tag}_run.csv"
    run_df.to_csv(run_csv_path, index=False)

    meta = {
        "model": args.model,
        "tag": model_tag,
        "num_images": len(run_df),
        "seed": args.seed,
        "checkpoint_path": runner.checkpoint_path,
        "repo_url": runner.repo_url,
        "prompt_config": runner.prompt_config,
        "input_resolution": runner.input_resolution,
        "mask_selection_rule": runner.mask_selection_rule,
        "mask_threshold_rule": runner.mask_threshold_rule,
        "device_name": runner.device_name,
        "load_time_s": load_time_s,
        "total_inference_time_s": total_time_s,
        "mean_inference_time_ms": float(run_df["inference_time_ms"].mean()) if len(run_df) else 0.0,
        "load_vram_mb": load_vram_mb,
        "peak_vram_mb": max(load_vram_mb, peak_vram_mb),
        "error_count": int(run_df["had_error"].sum()) if len(run_df) else 0,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cv2": cv2.__version__,
            "pandas": pd.__version__,
        },
    }
    meta_path = pred_dir / f"{model_tag}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{model_tag}] Done -> {run_csv_path} & {meta_path}")


if __name__ == "__main__":
    main()
