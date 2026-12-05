"""Unit and invariant tests for boundary dilation, 8-connected component selection, clustered bootstrap, and combined filtering."""

import sys
import torch  # MUST import torch first on Windows
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import binary_dilation, disk

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from run_boundary_experiment import (
    adaptive_radius_rule,
    clustered_paired_bootstrap_ci,
    dilate_exact_edt,
)
from run_dinov2_components import prepare_component_input
from evaluate_components_and_combined import (
    compute_auroc_and_auprc,
    compute_binary_classification_metrics,
    count_background_holes,
    fit_logistic_l2,
    predict_logistic_prob,
)


class TestBoundaryAndComponents(unittest.TestCase):
    def test_exact_edt_matches_skimage_disk_and_full_edt(self):
        rng = np.random.default_rng(123)
        for h, w in [(40, 50), (64, 64), (100, 80)]:
            m = np.zeros((h, w), dtype=bool)
            m[5:15, 10:22] = True
            # Border-touching component + isolated 1px pixel
            m[0:3, w - 4 : w] = True
            m[h - 1, 0] = True
            # Random noise speck
            ry, rx = rng.integers(20, h - 5), rng.integers(5, w - 5)
            m[ry, rx] = True

            edt_crop = dilate_exact_edt(m, max_r=5)
            edt_full = distance_transform_edt(~m)
            for r in [0, 1, 2, 3, 5]:
                got = m if r == 0 else (edt_crop <= float(r))
                exp_edt = edt_full <= float(r)
                self.assertTrue(np.array_equal(got, exp_edt), f"Mismatch vs full EDT at r={r}")
                if r == 0:
                    exp_disk = m
                else:
                    exp_disk = binary_dilation(m, disk(r))
                self.assertTrue(np.array_equal(got, exp_disk), f"Mismatch vs skimage disk at r={r}")
                # Verify boundary ring disjointness
                ring = got & (~m)
                self.assertEqual(int((ring & m).sum()), 0)
                self.assertEqual(int(got.sum()), int(m.sum()) + int(ring.sum()))

    def test_empty_mask_dilation(self):
        m = np.zeros((20, 30), dtype=bool)
        edt = dilate_exact_edt(m, max_r=5)
        for r in [0, 1, 2, 3, 5]:
            got = m if r == 0 else (edt <= float(r))
            self.assertEqual(int(got.sum()), 0)

    def test_unclipped_expansion_beyond_bbox(self):
        m = np.zeros((30, 30), dtype=bool)
        # Box is [10, 10, 20, 20]; mask sits right at the right/bottom box edge
        m[12:20, 12:20] = True
        own_box = np.zeros((30, 30), dtype=bool)
        own_box[10:20, 10:20] = True
        edt = dilate_exact_edt(m, max_r=2)
        m_d2 = edt <= 2.0
        ring = m_d2 & (~m)
        outside_ring = int((ring & (~own_box)).sum())
        self.assertGreater(outside_ring, 0, "Expansion beyond bounding box should not be clipped")

    def test_adaptive_rule_bounds(self):
        self.assertEqual(adaptive_radius_rule(100), 0)
        self.assertEqual(adaptive_radius_rule(4095), 0)
        self.assertEqual(adaptive_radius_rule(4096), 1)
        self.assertEqual(adaptive_radius_rule(32767), 1)
        self.assertEqual(adaptive_radius_rule(32768), 2)

    def test_clustered_bootstrap_accounts_for_intracluster_correlation(self):
        # 20 clusters of size 5 each, identical values within cluster (perfect ICC=1)
        rng = np.random.default_rng(42)
        cluster_vals = rng.normal(0.05, 0.10, size=20)
        a = np.repeat(cluster_vals, 5)
        b = np.zeros_like(a)
        cl_ids = np.repeat([f"img_{i:02d}" for i in range(20)], 5)
        ind_ids = np.array([f"inst_{i:03d}" for i in range(100)])

        res_cl = clustered_paired_bootstrap_ci(a, b, cl_ids, n_boot=2000, seed=42)
        res_ind = clustered_paired_bootstrap_ci(a, b, ind_ids, n_boot=2000, seed=42)
        width_cl = res_cl["ci95_high"] - res_cl["ci95_low"]
        width_ind = res_ind["ci95_high"] - res_ind["ci95_low"]
        self.assertAlmostEqual(res_cl["diff_a_minus_b"], res_ind["diff_a_minus_b"], places=12)
        self.assertGreater(width_cl, width_ind * 1.5, "Clustered CI must widen under positive ICC")
        self.assertEqual(res_cl["n_clusters"], 20)
        self.assertEqual(res_cl["n_instances"], 100)

    def test_8_connectivity_diagonal_vs_2px_gap(self):
        m = np.zeros((20, 20), dtype=np.uint8)
        # Diagonal pair (1-px 8-connected -> 1 component)
        m[2, 2] = 1
        m[3, 3] = 1
        # 2-pixel gap component -> separate component
        m[5, 3] = 1
        nc, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        self.assertEqual(nc - 1, 2)
        self.assertEqual(labels[2, 2], labels[3, 3])
        self.assertNotEqual(labels[3, 3], labels[5, 3])

    def test_reference_selection_prefers_in_box_and_preserves_full_component(self):
        # Comp A: 200 px outside box; Comp B: 100 px inside box + 50 px extending outside box
        m = np.zeros((40, 40), dtype=np.uint8)
        m[0:10, 0:20] = 1  # Comp A: area=200, in_box=0
        m[20:30, 15:30] = 1  # Comp B: area=150, box=[15, 20, 25, 30] -> in_box=100, outside=50
        tx1, ty1, tx2, ty2 = 15, 20, 25, 30
        nc, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        in_box_counts = np.bincount(labels[ty1:ty2, tx1:tx2].ravel(), minlength=nc)
        cands = [
            {"lbl": k, "area": int(stats[k, cv2.CC_STAT_AREA]), "in_box": int(in_box_counts[k])}
            for k in range(1, nc)
        ]
        ref = max(cands, key=lambda d: (d["in_box"], d["area"]))
        self.assertEqual(ref["area"], 150)
        self.assertEqual(ref["in_box"], 100)
        # Preserves full component (all 150 px, not clipped to 100 px)
        self.assertEqual(int((labels == ref["lbl"]).sum()), 150)

    def test_combined_dilation_never_reintroduces_rejected_pixels(self):
        accepted = np.zeros((30, 30), dtype=bool)
        accepted[10:20, 10:20] = True
        rejected = np.zeros((30, 30), dtype=bool)
        # 2 pixels away from accepted
        rejected[10:15, 22:26] = True
        edt = dilate_exact_edt(accepted, max_r=3)
        naive_dil = edt <= 3.0
        self.assertGreater(int((naive_dil & rejected).sum()), 0)
        safe_dil = naive_dil & (~rejected)
        self.assertEqual(int((safe_dil & rejected).sum()), 0)
        self.assertEqual(int((safe_dil & accepted).sum()), int(accepted.sum()))

    def test_dinov2_input_preparation_excludes_background_and_other_components(self):
        img = np.full((60, 100, 3), 255, dtype=np.uint8)
        # Target component: dark blue horizontal strip [20:40, 10:90] (aspect 4:1)
        img[20:40, 10:90] = (10, 20, 200)
        # Distractor disconnected component inside tight bbox: bright red patch at [20:25, 45:55]
        img[20:25, 45:55] = (255, 0, 0)

        comp_mask = np.zeros((60, 100), dtype=bool)
        comp_mask[20:40, 10:90] = True
        comp_mask[20:25, 45:55] = False  # Excluded distractor!

        img_alt = img.copy()
        img_alt[20:25, 45:55] = (0, 255, 0)  # Changed distractor color
        img_alt[0:10, 0:10] = (0, 0, 0)  # Changed background outside crop

        chw1, w1, sc1 = prepare_component_input(img, comp_mask, [10, 20, 90, 40])
        chw2, w2, sc2 = prepare_component_input(img_alt, comp_mask, [10, 20, 90, 40])

        self.assertEqual(chw1.shape, (3, 518, 518))
        self.assertEqual(w1.shape, (37 * 37,))
        self.assertGreater(float(w1.sum()), 0.0)
        self.assertAlmostEqual(sc1, 518.0 / 80.0, places=4)
        # Zero leakage from distractor or background
        self.assertTrue(np.allclose(chw1, chw2, atol=1e-6))
        self.assertTrue(np.allclose(w1, w2, atol=1e-6))
        # Top and bottom letterbox padding rows must be exact 0.0 (ImageNet mean)
        self.assertTrue(np.allclose(chw1[:, :100, :], 0.0, atol=1e-6))
        self.assertTrue(np.allclose(chw1[:, -100:, :], 0.0, atol=1e-6))

    def test_dinov2_tiny_1x1_component_fallback(self):
        img = np.zeros((20, 20, 3), dtype=np.uint8)
        img[10, 10] = (200, 150, 100)
        cm = np.zeros((20, 20), dtype=bool)
        cm[10, 10] = True
        chw, w, sc = prepare_component_input(img, cm, [10, 10, 11, 11])
        self.assertEqual(chw.shape, (3, 518, 518))
        self.assertGreater(float(w.sum()), 0.0)
        self.assertAlmostEqual(sc, 518.0, places=4)

    def test_count_background_holes(self):
        m_solid = np.zeros((20, 20), dtype=bool)
        m_solid[4:16, 4:16] = True
        self.assertEqual(count_background_holes(m_solid), 0)

        m_donut = m_solid.copy()
        m_donut[8:12, 8:12] = False
        self.assertEqual(count_background_holes(m_donut), 1)

        m_two_holes = m_donut.copy()
        m_two_holes[5:7, 5:7] = False
        self.assertEqual(count_background_holes(m_two_holes), 2)

        # Border-touching U-shape is NOT an enclosed hole
        m_u = m_solid.copy()
        m_u[4:10, 8:12] = False
        self.assertEqual(count_background_holes(m_u), 0)

        # Bridging two ends of a C-shape creates a new enclosed hole!
        m_c = np.zeros((20, 20), dtype=bool)
        m_c[5:15, 5:8] = True
        m_c[5:8, 8:14] = True
        m_c[12:15, 8:14] = True
        m_c[9:11, 13:15] = True  # 1px gap above and below tip -> 0 holes initially
        self.assertEqual(count_background_holes(m_c), 0)
        edt_c = dilate_exact_edt(m_c, max_r=1)
        m_c_d1 = edt_c <= 1.0
        self.assertGreaterEqual(count_background_holes(m_c_d1), 1)

    def test_auroc_auprc_and_logistic_fit(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        s_perfect = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        auroc, auprc = compute_auroc_and_auprc(y, s_perfect)
        self.assertAlmostEqual(auroc, 1.0, places=6)
        self.assertAlmostEqual(auprc, 1.0, places=6)

        m = compute_binary_classification_metrics(
            y_true=y, y_pred_pos=(s_perfect >= 0.5).astype(int), areas_px=np.array([10, 20, 30, 40, 50, 60])
        )
        self.assertAlmostEqual(m["f1"], 1.0, places=6)
        self.assertAlmostEqual(m["far"], 0.0, places=6)
        self.assertAlmostEqual(m["frr"], 0.0, places=6)
        self.assertEqual(m["fg_px_discarded"], 0)
        self.assertEqual(m["unwanted_px_removed"], 60)

        X = s_perfect[:, None]
        w, b, mu, sd = fit_logistic_l2(X, y.astype(float), reg=0.5)
        probs = predict_logistic_prob(X, w, b, mu, sd)
        self.assertTrue(np.all(probs[3:] > probs[:3]))

    def test_metadata_schema_json_compiles_to_pyarrow_parquet(self):
        import json
        import pyarrow as pa

        schema_doc = json.loads((ROOT_DIR / "METADATA_SCHEMA.json").read_text(encoding="utf-8"))
        type_map = {
            "string": pa.string(),
            "int32": pa.int32(),
            "int64": pa.int64(),
            "float32": pa.float32(),
            "bool": pa.bool_(),
            "list<int32>": pa.list_(pa.int32()),
            "list<string>": pa.list_(pa.string()),
            "map<string, float32>": pa.map_(pa.string(), pa.float32()),
            "map<string, string>": pa.map_(pa.string(), pa.string()),
        }
        pa_fields = [
            pa.field(f["name"], type_map[f["parquet_type"]], nullable=f["nullable"])
            for f in schema_doc["fields"]
        ]
        pa_schema = pa.schema(pa_fields)
        names = set(pa_schema.names)
        required_min = {
            "instance_id", "source_image_id", "source_split", "source_image_sha256",
            "wnid", "class_name", "box_idx", "original_bbox_xyxy", "corrected_bbox_xyxy",
            "orig_width", "orig_height", "crop_bbox_xyxy", "raw_mask_area_px",
            "component_filtered_mask_area_px", "expanded_mask_area_px", "hq_sam2_pred_iou",
            "connectivity_convention", "connected_component_count", "reference_component_id",
            "largest_component_area_px", "largest_component_fraction", "secondary_component_ids",
            "component_similarity_scores", "similarity_threshold", "accepted_component_ids",
            "rejected_component_ids", "component_rejection_reasons", "feature_extractor_architecture",
            "feature_extractor_checkpoint", "boundary_expansion_radius_px", "additional_retained_px",
            "is_occluded", "is_truncated", "is_duplicate_candidate", "qc_status",
            "segmentation_checkpoint_sha256", "raw_mask_path", "filtered_mask_path",
            "expanded_mask_path", "raw_fg_path", "filtered_fg_path", "expanded_fg_path",
            "jpeg_decode_warning",
        }
        missing = required_min - names
        self.assertEqual(missing, set(), f"Missing metadata fields: {missing}")

        # Verify empty/rejected masks are safely representable (nullable crop & fg fields)
        fmap = {f["name"]: f for f in schema_doc["fields"]}
        for nfield in ["crop_bbox_xyxy", "crop_width", "crop_height", "reference_component_id", "raw_fg_path", "filtered_fg_path", "expanded_fg_path"]:
            self.assertTrue(fmap[nfield]["nullable"], f"{nfield} must be nullable for empty/rejected masks")

    def test_preprocessing_config_yaml_matches_recorded_hashes_and_thresholds(self):
        import json
        import yaml

        cfg = yaml.safe_load((ROOT_DIR / "PREPROCESSING_CONFIG.yaml").read_text(encoding="utf-8"))
        dino_meta = json.loads((ROOT_DIR / "outputs" / "instance_eval" / "dinov2_run_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["semantic_component_filtering"]["feature_extractor"]["checkpoint_sha256"], dino_meta["checkpoint_sha256"])
        self.assertEqual(cfg["semantic_component_filtering"]["feature_extractor"]["architecture"], dino_meta["architecture"])
        self.assertEqual(cfg["semantic_component_filtering"]["similarity_policy"]["c2_calibrated_threshold"], 0.3)
        self.assertEqual(cfg["boundary_preservation"]["recommended_fixed_variant"], "D0")
        self.assertEqual(cfg["boundary_preservation"]["recommended_fixed_radius_px"], 0)
        self.assertEqual(cfg["connected_component_analysis"]["qc_flag_triggers"]["near_tie_secondary_ratio_ge"], 0.80)
        self.assertEqual(cfg["connected_component_analysis"]["qc_flag_triggers"]["ref_peer_box_intrusion_ratio_ge"], 0.25)

    def test_reference_annotations_zero_image_leakage(self):
        import pandas as pd

        ref = pd.read_csv(ROOT_DIR / "COMPONENT_REFERENCE_ANNOTATIONS.csv")
        self.assertEqual(len(ref), 209)
        cal_imgs = set(ref.loc[ref["eval_split"] == "calibration", "image_id"])
        eval_imgs = set(ref.loc[ref["eval_split"] == "held_out_eval", "image_id"])
        self.assertEqual(len(cal_imgs & eval_imgs), 0, "Source image leaked across calibration and held_out_eval")
        self.assertEqual(len(cal_imgs | eval_imgs), 127)

    def test_deliverables_consistency_and_guarded_reintroduction_zero(self):
        import pandas as pd

        imc = pd.read_csv(ROOT_DIR / "INSTANCE_MODEL_COMPARISON.csv").set_index("model_tag").loc["hq_sam2"]
        dil = pd.read_csv(ROOT_DIR / "DILATION_COMPARISON.csv").set_index("variant")
        d0 = dil.loc["D0"]
        self.assertAlmostEqual(float(d0["t1_miou"]), float(imc["t1_miou"]), places=10)
        self.assertAlmostEqual(float(d0["t1_boundary_iou"]), float(imc["t1_boundary_iou"]), places=10)
        self.assertAlmostEqual(float(d0["t2_unclipped_miou"]), float(imc["t2_unclipped_iou_valid"]), places=10)

        strat = pd.read_csv(ROOT_DIR / "COMPONENT_STRATEGY_COMPARISON.csv")
        c0_t1 = strat[(strat["eval_slice"] == "tier1_all") & (strat["strategy"] == "C0")].iloc[0]
        self.assertAlmostEqual(float(c0_t1["miou"]), float(imc["t1_miou"]), places=10)

        comb = pd.read_csv(ROOT_DIR / "COMBINED_PREPROCESSING_COMPARISON.csv")
        self.assertEqual(int(comb["rejected_px_guarded_reintro_total"].max()), 0)
        c0d0_t1 = comb[(comb["eval_slice"] == "tier1_all") & (comb["combo"] == "C0+D0")].iloc[0]
        self.assertAlmostEqual(float(c0d0_t1["miou"]), float(imc["t1_miou"]), places=10)
        self.assertIn("total_holes_created", comb.columns)
        self.assertIn("connections_formed_total", comb.columns)
        self.assertIn("bg_bridging_accepted_px_total", comb.columns)

        # Threshold sweep must cover full observed range (including negative CLS cosine similarities)
        sta = pd.read_csv(ROOT_DIR / "SIMILARITY_THRESHOLD_ANALYSIS.csv")
        for meth in sta["method"].unique():
            sub_ho = sta[(sta["eval_split"] == "held_out_eval") & (sta["method"] == meth)]
            self.assertAlmostEqual(float(sub_ho["recall"].max()), 1.0, places=6, msg=f"{meth} held-out recall max < 1.0")
            self.assertAlmostEqual(float(sub_ho["far"].max()), 1.0, places=6, msg=f"{meth} held-out FAR max < 1.0")

        pcr = pd.read_csv(ROOT_DIR / "PER_COMPONENT_RESULTS.csv")
        self.assertEqual(len(pcr), 11366)
        self.assertEqual(int((pcr["is_reference"] == 1).sum()), 2352)
        self.assertEqual(int((pcr["is_reference"] == 0).sum()), 9014)

        # Integrity & disproportionality artifacts exist and match cohort size
        import json
        integ = json.loads((ROOT_DIR / "outputs" / "instance_eval" / "COHORT_INTEGRITY_AUDIT.json").read_text(encoding="utf-8"))
        self.assertEqual(integ["cohort_images"], 1000)
        self.assertEqual(integ["cohort_instances"], 2352)
        disp = pd.read_csv(ROOT_DIR / "outputs" / "instance_eval" / "COMPONENT_FILTERING_DISPROPORTIONALITY.csv")
        self.assertGreaterEqual(len(disp), 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
