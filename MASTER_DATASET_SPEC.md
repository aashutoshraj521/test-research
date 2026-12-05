# Master Dataset Implementation Specification: `ImageNet-Instance-Foreground`

**Status:** Architecture & preprocessing specification prepared for independent review prior to full ILSVRC2012-1K extraction. **Do not generate the complete dataset until Experiments A, B, C, and Combined Validation have been independently reviewed and signed off.**

---

## 1. Scope & Core Design Principles

`ImageNet-Instance-Foreground` is an instance-level, modal foreground repository derived from **ImageNet-1K (ILSVRC2012 CLS-LOC)** training and validation partitions, constructed for downstream Open Set Recognition (OSR) and fine-grained recognition research.

1. **Sample unit**: One distinct, validated ILSVRC2012 XML target bounding box = one independent dataset sample (`<source_image_id>__box_<idx:02d>`), labeled with its XML WordNet synset ID (`wnid`).
2. **Modal segmentation only**: Preserve strictly visible object regions. Do **not** run generative inpainting, reconstruct occluded regions, or merge/reposition disconnected components. Accepted disconnected parts retain their exact native relative spatial coordinates inside transparent RGBA gaps.
3. **Bit-exact RGB & native geometry**: Preserve original uint8 RGB pixels bit-for-bit, native resolution, and native aspect ratio. Never permanently resize images, never clip masks to imperfect XML boxes, and never synthesize backgrounds.
4. **Non-destructive master archive**: Store raw HQ-SAM 2 masks, component-filtered masks, and boundary-expanded masks permanently so downstream researchers can audit or re-parameterize any stage without rerunning segmentation inference.
5. **Reproducible embedding archive**: Store frozen DINOv2 ViT-g/14 component embeddings (or exact crop/mask coordinates + checkpoint SHA-256) so similarity decisions can be reproduced bit-for-bit.

---

## 2. Repository Directory Architecture

```text
ImageNet-Instance-Foreground/
├── annotations/
│   ├── metadata.parquet              # Primary instance-level table (schema: METADATA_SCHEMA.json)
│   ├── class_mapping.json            # Bidirectional WNID <-> class_id <-> human_name mapping
│   └── source_manifest.csv           # Audited source ILSVRC2012 images (train + val) with hashes & exclusions
├── masks/
│   ├── raw/                          # Permanent unfiltered HQ-SAM 2 binary PNGs {0, 1} (native HxW)
│   ├── component_filtered/           # Post 8-CC + similarity filtering binary PNGs {0, 1} (native HxW)
│   └── boundary_expanded/            # Final boundary-expanded binary PNGs {0, 1} (native HxW)
├── foregrounds/
│   ├── raw/                          # Lossless cropped RGBA PNGs from masks/raw/
│   ├── component_filtered/           # Lossless cropped RGBA PNGs from masks/component_filtered/
│   └── boundary_expanded/            # Lossless cropped RGBA PNGs from masks/boundary_expanded/
├── components/
│   ├── metadata/                     # Per-component parquet/CSV shards (1px 8-CC geometry + similarity)
│   └── embeddings/                   # Float16 compressed NPZ/Parquet shards of DINOv2 ViT-g/14 embeddings
├── quality_control/
│   ├── flagged_instances.csv         # Reference ambiguity, low pred IoU, peer intrusion, or spill flags
│   ├── rejected_components.csv       # Excluded secondary components with similarity scores & reasons
│   ├── duplicate_candidates.csv      # Redundant/overlapping XML boxes & mask IoU >= 0.70 pairs
│   └── rejected_annotations.csv      # Excluded corrupt, zero-area, invalid WNID, or empty-mask inputs
├── splits/
│   ├── train.csv                     # Official ILSVRC2012 train instances (grouped strictly by source_image_id)
│   └── validation.csv                # Official ILSVRC2012 validation instances (grouped strictly by source_image_id)
├── reports/                          # Validation reports & statistical summaries
├── scripts/                          # Deterministic extraction, QA, and verification scripts
├── config.yaml                       # Active extraction configuration (see PREPROCESSING_CONFIG.yaml)
├── README.md
└── DATASET_CARD.md
```

---

## 3. Authoritative Preprocessing Pipeline (12-Step Sequence)

Every eligible image containing at least one valid target bounding box executes the following deterministic sequence (aligned with [PREPROCESSING_CONFIG.yaml](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PREPROCESSING_CONFIG.yaml) and [PREPROCESSING_RECOMMENDATION.md](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PREPROCESSING_RECOMMENDATION.md)):

1. **Image & XML Ingestion**: Decode RGB image respecting EXIF orientation (`ImageOps.exif_transpose`), verify decodability (capturing silent libjpeg corrupt-Huffman / extraneous-byte stderr warnings and flagging `CORRUPT_JPEG_DECODE` for review) and non-zero dimensions `(W, H)`, parse ILSVRC2012 PASCAL VOC XML, validate WordNet `wnid` (`n\d{8}`), proportionally scale bounding boxes if `(W, H) != (xml_W, xml_H)`, clamp to `[0..W, 0..H]`, and reject/log zero-area or invalid boxes into `quality_control/rejected_annotations.csv`.
2. **Segmentation Extraction (`HQ-SAM 2`)**: Load `sam2.1_hq_hiera_large.pt` (`sha256: 03b8be4b4f282c3d7365715a033918d9ac67cbc597660ccc274448aa1c8cdb05`). Compute image embedding once per image; prompt each validated target box `[x1, y1, x2, y2]` independently (`multimask_output=False`, `hq_token_only=False`, `bfloat16`), saving permanent raw binary mask `masks/raw/<wnid>/<instance_id>.png` (`uint8 {0, 1}`) and native `iou_predictions` + `stability_score`. Flag empty masks (`raw_mask_area_px == 0`).
3. **1-Pixel 8-Connected Component Decomposition**: Apply `cv2.connectedComponentsWithStats(raw_mask, connectivity=8)` strictly on the **undilated** raw mask (no prior dilation, morphological closing, or hole filling).
4. **Reference Component Identification (`C1`)**: Select `C1` primarily by foreground pixel count inside `corrected_bbox_xyxy` (tie-breaking by total component area). Preserve `C1`'s **full** predicted region (not clipped to the box). Flag instances for quality review (`qc_status = FLAGGED_FOR_REVIEW`) if `C1` has zero pixels in target box, differs from global largest area, has `< 50%` overlap with target box, has `largest_component_fraction < 0.50`, near-ties (`>= 80%`) with another component, has `hq_sam2_pred_iou < 0.70`, or intrudes (`>= 25%` exclusive peer box or `>= 1` disjoint peer target) into peer boxes.
5. **Component Feature Extraction (`DINOv2 ViT-g/14`)**: For each component `C_k` in multi-component masks (`n_comps >= 2`), extract its tight RGB crop, apply `C_k`'s binary mask (zeroing background and other disconnected components to ImageNet mean RGB in normalized space), resize preserving aspect ratio into `518x518` with centered letterbox padding, and compute L2-normalized **foreground-weighted masked average pooling** over the `37x37` patch tokens of frozen `vit_giant_patch14_dinov2.lvd142m`.
6. **Reference Cosine Similarity**: Compute `similarity(C1, Ck) = dot(f_1, f_k) / (||f_1|| * ||f_k||)` strictly against `C1` (no transitive secondary-to-secondary chaining).
7. **Component Acceptance / Rejection Filtering**: Apply the validated default **`C2` semantic similarity policy** (`dinov2_cos_sim_masked >= 0.300`) against `C1`, preserving all visible occluded fragments while filtering low-similarity isolated background debris. Record all decisions (including uncertain margin `[0.26, 0.34)`, `< 25 px` low-info flag, and rejected reasons) into `quality_control/rejected_components.csv`.
8. **Logical-OR Mask Combination**: Combine accepted component masks via pixel-wise logical OR while preserving native relative coordinates and transparent background/occlusion gaps (`masks/component_filtered/`).
9. **Boundary Expansion (Post-Filtering)**: Apply the validated fixed-radius default **`D0` (`0 px`)** (or opt-in scale-adaptive **`D_adapt` [`0 px` `<4,096 px`, `1 px` `4,096–32,767 px`, `2 px` `>=32,768 px`]**) using exact Euclidean distance transform (`scipy.ndimage.distance_transform_edt`), clamped only to native image boundaries (never clipped to XML box) and **strictly masked against `~rejected_union`** (`guarded dilation`) so rejected component pixels are never reintroduced (`masks/boundary_expanded/`). Record any artificial connections formed across retained components or background holes filled.
10. **Original RGB Extraction**: Extract original uint8 RGB values onto the retained mask, setting non-mask pixels strictly to `(0, 0, 0, 0)` (zero RGB, alpha = 0) and retained mask pixels to `(R, G, B, 255)`.
11. **Tight Lossless Foreground Cropping**: Crop the RGBA array to the tight bounding box `[cx1, cy1, cx2, cy2]` enclosing the final expanded mask (storing exact `crop_bbox_xyxy` relative to `(W, H)`).
12. **Lossless Serialization & Metadata Commit**: Save lossless PNG masks and RGBA foregrounds, write component embeddings shard, and commit validated instance row conforming to [METADATA_SCHEMA.json](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/METADATA_SCHEMA.json) into `annotations/metadata.parquet`.

---

## 4. Storage Formats & Integrity Guarantees

| Artifact | Format & Encoding | Coordinate Frame | Compression | Verification Check |
|---|---|---|---|---|
| **Masks** (`raw`, `component_filtered`, `boundary_expanded`) | 8-bit single-channel PNG (`{0, 1}`) | Native `(W, H)` | Lossless PNG | `shape == (H, W)` and `unique <= {0, 1}` |
| **Foregrounds** (`raw`, `component_filtered`, `boundary_expanded`) | 8-bit RGBA PNG (`alpha in {0, 255}`) | Tight crop `[cx1, cy1, cx2, cy2]` | Lossless PNG | Bit-exact RGB match against original image on `alpha == 255`; `(0,0,0,0)` elsewhere (`null` paths & crop dims if empty mask) |
| **Primary Metadata** | Apache Parquet (`annotations/metadata.parquet`) | Instance-level PK `instance_id` | Snappy/ZSTD | Strictly validated against `METADATA_SCHEMA.json` |
| **Component Embeddings** | Float16 compressed NPZ/Parquet | Keyed by `component_id` | Zlib/Snappy | Unit L2 norm within `1e-3` |

---

## 5. Quality Control, Duplicate Auditing & Partition Integrity

1. **Annotation Validation (`quality_control/rejected_annotations.csv`)**: Verify file existence, JPEG decodability (`Image.verify()` + full RGB decode + libjpeg stderr corruption warning capture for `CORRUPT_JPEG_DECODE` flagging, since `ILSVRC2012_val_00020005.JPEG`-style Huffman corruptions otherwise decode silently with green artifacts), EXIF orientation consistency, valid WordNet synset membership, positive box dimensions (`x2 > x1, y2 > y1`), and non-empty segmentation output (`raw_mask_area_px == 0` -> `qc_status = REJECTED`, nullable crop/fg fields).
2. **Duplicate Detection (`quality_control/duplicate_candidates.csv`)**:
   - **Within-image box/mask duplicates**: Flag pairs with `box_iou >= 0.50`, `box_containment >= 0.90`, or `mask_iou >= 0.70` (which prior validation showed accounts for `100%` of high-overlap extractions in multi-target ILSVRC2012 XMLs). Flag rather than silently dropping overlapping distinct objects.
   - **Dataset-wide source image duplicates**: Record exact SHA-256 (`source_image_sha256`) and 64-bit perceptual dHash (`source_image_dhash`); flag exact matches or Hamming distance `<= 4` (`source_near_duplicate_flag`).
3. **Partition & Leakage Prevention**: Preserve official ILSVRC2012 `train` and `validation` partitions; enforce a hard invariant that **all instances sharing the same `source_image_id`** (and exact/near-duplicate source cluster) remain in the same split (`len(train_images & val_images) == 0`).
4. **Confidence & Bias Auditing**: Store `hq_sam2_pred_iou` and `hq_sam2_stability_score` without imposing unvalidated hard confidence-drop thresholds that could bias long-tail or occluded categories. Track pre- vs. post-extraction class counts across all 1,000 ImageNet classes, object size strata, and occlusion rates.
