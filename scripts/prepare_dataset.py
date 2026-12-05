"""Prepare, audit, and stratify the ImageNet-S919 + ILSVRC2012 bounding-box dataset."""

import argparse
import json
import os
import re
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image


def load_imagenets_taxonomy(repo_dir: Path) -> Tuple[Dict[str, int], Dict[int, str], Dict[str, str]]:
    """Load ImageNet-S919 WNID -> class_id (1..919) and human-readable names."""
    cats_path = repo_dir / "data" / "categories" / "ImageNetS_categories_im919.txt"
    wnids = cats_path.read_text(encoding="utf-8").splitlines()
    wnid_to_cid = {w.strip(): idx + 1 for idx, w in enumerate(wnids) if w.strip()}

    data_py = (repo_dir / "data" / "data.py").read_text(encoding="utf-8")
    m = re.search(r'self\.classes_919\s*=\s*"([^"]+)"', data_py)
    if not m:
        raise RuntimeError("Could not parse self.classes_919 from ImageNet-S data.py")
    names = [s.strip() for s in m.group(1).split(", ")]
    if len(names) != len(wnid_to_cid):
        raise RuntimeError(f"Class count mismatch: {len(names)} names vs {len(wnid_to_cid)} wnids")

    cid_to_name = {idx + 1: name for idx, name in enumerate(names)}
    wnid_to_name = {w: cid_to_name[cid] for w, cid in wnid_to_cid.items()}
    return wnid_to_cid, cid_to_name, wnid_to_name


def is_fur_feather_category(wnid: str) -> bool:
    """
    Identify ImageNet-1K animal categories characterized by fur, hair, or feathers
    using standard ILSVRC2012 WordNet synset ranges (birds, mammals, arachnids).
    """
    # In ImageNet-1K WordNet IDs:
    # n01514668 .. n01616318 (galliform birds), n01795545 .. n01860187 (grouse/parrots/swans/etc.),
    # n02002556 .. n02058221 (wading/water birds), n02085620 .. n02138441 (dogs/foxes/cats/bears),
    # n02325366 .. n02509815 (rabbits/rodents/hoofed/primates)
    num = int(wnid[1:])
    ranges = [
        (1514668, 1622779),
        (1795545, 1860187),
        (2002556, 2058221),
        (2085620, 2138441),
        (2325366, 2509815),
    ]
    return any(lo <= num <= hi for lo, hi in ranges)


def compute_image_difficult_features(
    img_rgb: np.ndarray,
    seg_ids: np.ndarray,
    target_cid: int,
    boxes_xyxy: List[List[int]],
    any_truncated: bool,
    wnid: str,
) -> Dict[str, float]:
    """Compute objective, deterministic visual/geometric attributes for difficult-case tagging."""
    h, w = seg_ids.shape
    total_px = float(h * w)
    valid = seg_ids != 1000
    gt = seg_ids == target_cid
    fg_area = int(gt.sum())
    fg_ratio = fg_area / total_px

    other_fg_ids = [int(x) for x in np.unique(seg_ids) if x not in (0, 1000, target_cid)]
    other_fg_mask = np.isin(seg_ids, other_fg_ids) if other_fg_ids else np.zeros((h, w), dtype=bool)
    touches_boundary = bool(gt[0, :].any() or gt[-1, :].any() or gt[:, 0].any() or gt[:, -1].any())

    # Connected components of GT target mask (split parts indicate occlusion or multi-instance)
    num_labels, _ = cv2.connectedComponents(gt.astype(np.uint8))
    num_gt_components = max(0, int(num_labels) - 1)

    # Non-target foreground pixels inside target bounding boxes (direct occlusion signal)
    box_union_mask = np.zeros((h, w), dtype=bool)
    for x1, y1, x2, y2 in boxes_xyxy:
        cx1, cy1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        cx2, cy2 = max(cx1 + 1, min(w, x2)), max(cy1 + 1, min(h, y2))
        box_union_mask[cy1:cy2, cx1:cx2] = True
    box_area = max(1, int(box_union_mask.sum()))
    other_fg_in_box_ratio = float(np.logical_and(box_union_mask, other_fg_mask).sum()) / float(box_area)

    # Color similarity between GT foreground and local 15-px background ring in CIE Lab
    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    kernel15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    dilated = cv2.dilate(gt.astype(np.uint8), kernel15, iterations=1) > 0
    ring_bg = dilated & (~gt) & valid
    if ring_bg.sum() < 50:
        ring_bg = (~gt) & valid

    fg_lab = img_lab[gt]
    bg_lab = img_lab[ring_bg] if ring_bg.sum() > 0 else fg_lab
    delta_e_ring = float(np.linalg.norm(fg_lab.mean(axis=0) - bg_lab.mean(axis=0)))

    # 3D Lab color histogram Bhattacharyya similarity (0..1, higher = more similar colors)
    h_fg = cv2.calcHist([img_lab], [0, 1, 2], gt.astype(np.uint8), [8, 8, 8], [0, 256, 0, 256, 0, 256])
    h_bg = cv2.calcHist([img_lab], [0, 1, 2], ring_bg.astype(np.uint8), [8, 8, 8], [0, 256, 0, 256, 0, 256])
    cv2.normalize(h_fg, h_fg, alpha=1.0, norm_type=cv2.NORM_L1)
    cv2.normalize(h_bg, h_bg, alpha=1.0, norm_type=cv2.NORM_L1)
    bhattacharyya_dist = float(cv2.compareHist(h_fg, h_bg, cv2.HISTCMP_BHATTACHARYYA))
    color_hist_sim = max(0.0, 1.0 - bhattacharyya_dist)

    # Background clutter: Sobel gradient magnitude mean & Shannon entropy outside foreground
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    bg_mask_all = (~gt) & valid
    bg_grad_mean = float(grad_mag[bg_mask_all].mean()) if bg_mask_all.sum() > 0 else 0.0
    bg_edge_density = float((grad_mag[bg_mask_all] > 40.0).mean()) if bg_mask_all.sum() > 0 else 0.0

    # Boundary contrast along GT contour (used for camouflage detection)
    padded = cv2.copyMakeBorder(gt.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    k3 = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(padded, k3, iterations=1)[1 : h + 1, 1 : w + 1]
    contour = (gt.astype(np.uint8) - eroded) > 0
    boundary_grad = float(grad_mag[contour].mean()) if contour.sum() > 0 else 0.0

    # Thinness & boundary complexity via Distance Transform + perimeter/area
    edt = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, 5)
    thin_frac_3px = float((edt[gt] <= 3.0).mean()) if fg_area > 0 else 0.0
    perimeter = float(contour.sum())
    isoperimetric_q = float((4.0 * np.pi * fg_area) / max(1.0, perimeter * perimeter))

    return {
        "fg_ratio": fg_ratio,
        "other_fg_count": len(other_fg_ids),
        "touches_boundary": int(touches_boundary),
        "num_gt_components": num_gt_components,
        "other_fg_in_box_ratio": other_fg_in_box_ratio,
        "any_truncated": int(any_truncated),
        "delta_e_ring": delta_e_ring,
        "color_hist_sim": color_hist_sim,
        "bg_grad_mean": bg_grad_mean,
        "bg_edge_density": bg_edge_density,
        "boundary_grad": boundary_grad,
        "thin_frac_3px": thin_frac_3px,
        "isoperimetric_q": isoperimetric_q,
        "is_fur_feather_tax": int(is_fur_feather_category(wnid)),
    }


def extract_matched_images_from_tar(tar_path: Path, needed_files: set, out_dir: Path) -> Dict[str, Path]:
    """Extract only the matched ILSVRC2012 validation JPEGs from the tar archive."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = {}
    remaining = set()
    for fname in needed_files:
        p = out_dir / fname
        if p.exists() and p.stat().st_size > 0:
            existing[fname] = p
        else:
            remaining.add(fname)

    if remaining:
        print(f"Extracting {len(remaining)} matched images from {tar_path} ...")
        with tarfile.open(tar_path, "r") as tf:
            for member in tf:
                base = os.path.basename(member.name)
                if base in remaining and member.isfile():
                    dst = out_dir / base
                    with tf.extractfile(member) as src_f, open(dst, "wb") as out_f:
                        out_f.write(src_f.read())
                    existing[base] = dst
                    remaining.remove(base)
                    if not remaining:
                        break
    print(f"Extracted/verified {len(existing)} matched images (missing from tar: {len(remaining)})")
    return existing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tar-path", type=Path, default=Path("data/ILSVRC2012_img_val.tar"))
    parser.add_argument("--imgs-dir", type=Path, default=Path("data/imagenet_val_imgs"))
    parser.add_argument("--xml-dir", type=Path, default=Path("data/val"))
    parser.add_argument(
        "--seg-dir",
        type=Path,
        default=Path("data/ImageNetS919_anno/ImageNetS919/validation-segmentation"),
    )
    parser.add_argument("--imagenets-repo", type=Path, default=Path("repos/ImageNet-S"))
    parser.add_argument("--target-count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    wnid_to_cid, _, wnid_to_name = load_imagenets_taxonomy(args.imagenets_repo)
    mapping_path = args.imagenets_repo / "data" / "mapping" / "ImageNetS_im919_mapping_validation.txt"
    mappings = [l.strip() for l in mapping_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    audit = Counter()
    candidates = []
    for line in mappings:
        _, dst = line.split()
        wnid, img_file = dst.split("/")
        stem = os.path.splitext(img_file)[0]
        xml_path = args.xml_dir / f"{stem}.xml"
        mask_path = args.seg_dir / wnid / f"{stem}.png"

        if not mask_path.exists():
            audit["missing_mask"] += 1
            continue
        if not xml_path.exists():
            audit["missing_xml"] += 1
            continue

        root = ET.parse(xml_path).getroot()
        xml_w = int(root.find("size/width").text)
        xml_h = int(root.find("size/height").text)
        objs = root.findall("object")
        target_boxes = []
        other_xml_wnids = []
        any_truncated = False
        for o in objs:
            name = o.find("name").text.strip()
            if name == wnid:
                b = o.find("bndbox")
                box = [int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")]
                target_boxes.append(box)
                tr = o.find("truncated")
                if tr is not None and int(float(tr.text)) == 1:
                    any_truncated = True
            else:
                other_xml_wnids.append(name)

        if not target_boxes:
            audit["wnid_mismatch_xml"] += 1
            continue

        candidates.append(
            {
                "stem": stem,
                "img_file": img_file,
                "wnid": wnid,
                "cid": wnid_to_cid[wnid],
                "class_name": wnid_to_name[wnid],
                "xml_w": xml_w,
                "xml_h": xml_h,
                "boxes_raw": target_boxes,
                "any_truncated": any_truncated,
                "mask_path": str(mask_path),
                "xml_path": str(xml_path),
            }
        )

    needed_files = {c["img_file"] for c in candidates}
    img_paths = extract_matched_images_from_tar(args.tar_path, needed_files, args.imgs_dir)

    records = []
    for c in candidates:
        if c["img_file"] not in img_paths:
            audit["missing_jpeg_in_tar"] += 1
            continue
        img_path = img_paths[c["img_file"]]
        try:
            with Image.open(img_path) as im_pil:
                img_rgb = np.array(im_pil.convert("RGB"))
            with Image.open(c["mask_path"]) as m_pil:
                mask_rgb = np.array(m_pil.convert("RGB"))
        except Exception:
            audit["corrupt_image_or_mask"] += 1
            continue

        img_h, img_w = img_rgb.shape[:2]
        mask_h, mask_w = mask_rgb.shape[:2]
        if (img_w, img_h) != (mask_w, mask_h):
            audit["img_mask_dim_mismatch"] += 1
            continue

        seg_ids = mask_rgb[:, :, 1].astype(np.int32) * 256 + mask_rgb[:, :, 0].astype(np.int32)
        if int((seg_ids == c["cid"]).sum()) == 0:
            audit["empty_target_mask"] += 1
            continue

        # Correct bounding-box coordinates if XML dimensions differ from actual image dimensions
        dim_corrected = int((img_w, img_h) != (c["xml_w"], c["xml_h"]))
        sx = img_w / float(c["xml_w"]) if c["xml_w"] > 0 else 1.0
        sy = img_h / float(c["xml_h"]) if c["xml_h"] > 0 else 1.0
        boxes_corr = []
        valid_boxes = True
        for x1, y1, x2, y2 in c["boxes_raw"]:
            nx1 = max(0, min(img_w - 1, int(round(x1 * sx))))
            ny1 = max(0, min(img_h - 1, int(round(y1 * sy))))
            nx2 = max(0, min(img_w, int(round(x2 * sx))))
            ny2 = max(0, min(img_h, int(round(y2 * sy))))
            if nx2 <= nx1 or ny2 <= ny1:
                valid_boxes = False
                break
            boxes_corr.append([nx1, ny1, nx2, ny2])

        if not valid_boxes:
            audit["invalid_degenerate_box"] += 1
            continue

        if dim_corrected:
            audit["dim_corrected_boxes"] += 1
        audit["verified_valid"] += 1

        feats = compute_image_difficult_features(
            img_rgb=img_rgb,
            seg_ids=seg_ids,
            target_cid=c["cid"],
            boxes_xyxy=boxes_corr,
            any_truncated=c["any_truncated"],
            wnid=c["wnid"],
        )

        rec = {
            "image_id": c["stem"],
            "image_path": str(img_path),
            "mask_path": c["mask_path"],
            "xml_path": c["xml_path"],
            "wnid": c["wnid"],
            "class_id": c["cid"],
            "class_name": c["class_name"],
            "width": img_w,
            "height": img_h,
            "xml_width": c["xml_w"],
            "xml_height": c["xml_h"],
            "dim_corrected": dim_corrected,
            "num_target_boxes": len(boxes_corr),
            "boxes_xyxy_json": json.dumps(boxes_corr),
        }
        rec.update(feats)
        records.append(rec)

    df = pd.DataFrame(records)

    # Assign explicit, quantile/rule-based difficult-case boolean flags across the verified pool
    q_sim = float(df["color_hist_sim"].quantile(0.80))
    q_clutter = float(df["bg_grad_mean"].quantile(0.75))
    q_bgrad = float(df["boundary_grad"].quantile(0.25))
    q_thin = float(df["thin_frac_3px"].quantile(0.82))

    df["diff_small"] = (df["fg_ratio"] < 0.05).astype(int)
    df["diff_large"] = (df["fg_ratio"] > 0.40).astype(int)
    df["diff_multi_target"] = (df["num_target_boxes"] >= 2).astype(int)
    df["diff_multi_category"] = (df["other_fg_count"] >= 1).astype(int)
    df["diff_touch_boundary"] = df["touches_boundary"].astype(int)
    df["diff_similar_color"] = ((df["delta_e_ring"] < 18.0) | (df["color_hist_sim"] >= q_sim)).astype(int)
    df["diff_camouflaged"] = (
        (df["diff_similar_color"] == 1) & (df["boundary_grad"] <= q_bgrad)
    ).astype(int)
    df["diff_cluttered_bg"] = (df["bg_grad_mean"] >= q_clutter).astype(int)
    df["diff_thin_structure"] = (
        (df["thin_frac_3px"] >= q_thin) & (df["isoperimetric_q"] < 0.25)
    ).astype(int)
    df["diff_fur_feather_fine"] = (
        (df["is_fur_feather_tax"] == 1) & (df["isoperimetric_q"] < 0.45)
    ).astype(int)
    df["diff_partially_occluded"] = (
        (df["any_truncated"] == 1)
        | (df["other_fg_in_box_ratio"] >= 0.03)
        | (df["num_gt_components"] > df["num_target_boxes"])
    ).astype(int)

    df.to_csv("data/full_matched_metadata.csv", index=False)

    # Stratified representative selection covering all matched classes + difficult-case buckets
    rng = np.random.default_rng(args.seed)
    target_n = min(args.target_count, len(df))

    selected_idx = set()
    # 1) Guarantee all multi-category images (324) & strong difficult-case representation
    for col, cap in [
        ("diff_multi_category", 350),
        ("diff_camouflaged", 220),
        ("diff_thin_structure", 220),
        ("diff_small", 220),
        ("diff_multi_target", 250),
        ("diff_partially_occluded", 220),
    ]:
        pool = df.index[df[col] == 1].tolist()
        rng.shuffle(pool)
        for idx in pool[:cap]:
            if len(selected_idx) < target_n:
                selected_idx.add(idx)

    # 2) Ensure every single matched class (WNID) has at least 2 images where available
    by_class = defaultdict(list)
    for idx, wnid in zip(df.index, df["wnid"]):
        by_class[wnid].append(idx)
    class_keys = sorted(by_class.keys())
    for wnid in class_keys:
        c_idxs = [i for i in by_class[wnid] if i not in selected_idx]
        already = sum(1 for i in by_class[wnid] if i in selected_idx)
        need = max(0, 2 - already)
        rng.shuffle(c_idxs)
        for idx in c_idxs[:need]:
            if len(selected_idx) < target_n:
                selected_idx.add(idx)

    # 3) Fill remaining quota uniformly/stratified across remaining pool
    remaining_pool = [i for i in df.index if i not in selected_idx]
    rng.shuffle(remaining_pool)
    for idx in remaining_pool:
        if len(selected_idx) >= target_n:
            break
        selected_idx.add(idx)

    manifest_df = df.loc[sorted(selected_idx)].copy().reset_index(drop=True)
    manifest_df.to_csv("EVALUATION_MANIFEST.csv", index=False)

    summary = {
        "total_imagenets_val": len(mappings),
        "audit_counts": dict(audit),
        "verified_pool_size": len(df),
        "verified_pool_classes": int(df["wnid"].nunique()),
        "manifest_size": len(manifest_df),
        "manifest_classes": int(manifest_df["wnid"].nunique()),
        "thresholds": {
            "color_hist_sim_q80": q_sim,
            "bg_grad_mean_q75": q_clutter,
            "boundary_grad_q25": q_bgrad,
            "thin_frac_3px_q82": q_thin,
        },
        "manifest_difficult_counts": {
            col: int(manifest_df[col].sum())
            for col in manifest_df.columns
            if col.startswith("diff_")
        },
    }
    Path("data/dataset_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
