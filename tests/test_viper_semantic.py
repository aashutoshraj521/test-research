import unittest

import torch

from test_viper_model import fixture
from viper_osr.semantic import (
    CROSS_CONDITIONS, attention_rollout, background_probe, class_geometry, difficulty_subsets,
    extract_embeddings, feature_similarity, foreground_attribution, retrieval_accuracy,
)


class SemanticTests(unittest.TestCase):
    def test_rollout_and_patch_feature_alignment(self):
        model = fixture()
        image = torch.randn(2, 3, 8, 8)
        clean = extract_embeddings(model, image)
        shuffled = extract_embeddings(model, image, shuffled=True,
                                      generator=torch.Generator().manual_seed(17))
        self.assertEqual(tuple(clean["patches"].shape), (2, 4, 16))
        torch.testing.assert_close(feature_similarity(clean, clean)["cls"], torch.ones(2))
        self.assertEqual(tuple(feature_similarity(clean, shuffled)["patches"].shape), (2, 4))
        rollout = attention_rollout(model, image)
        self.assertEqual(tuple(rollout.shape), (2, 4))
        self.assertTrue(((rollout >= 0) & (rollout <= 1)).all())
        self.assertTrue((rollout.sum(-1) <= 1.000001).all())
        self.assertFalse(rollout.requires_grad)

    def test_aligned_masks_preserve_genuine_black_pixels(self):
        rgb = torch.tensor([[[[0, 150]], [[0, 150]], [[0, 150]]]], dtype=torch.uint8)
        mask = torch.tensor([[[True, False]]])
        swapped = background_probe(rgb, mask, torch.full_like(rgb, 100))
        self.assertEqual(swapped.flatten().tolist(), [0, 100] * 3)
        torch.testing.assert_close(background_probe(rgb, mask), rgb)
        attribution = foreground_attribution(torch.tensor([[1., -3.]]), mask.flatten(1))
        torch.testing.assert_close(attribution, torch.tensor([.25]))

    def test_retrieval_excludes_same_source_and_geometry(self):
        features = torch.tensor([[1., 0.], [.9, .1], [0., 1.], [.1, .9]])
        labels = torch.tensor([0, 0, 1, 1])
        result = class_geometry(features, labels)
        self.assertGreater(result["between_mean_distance"], 1)
        for value in result["within_mean_sq_distance"].values():
            self.assertAlmostEqual(value, .005)
        self.assertEqual(retrieval_accuracy(features, features, labels, labels,
                                           "abcd", "abcd").item(), 1)
        self.assertEqual(len(CROSS_CONDITIONS), 4)

    def test_hard_easy_comparisons_use_the_same_known_rows(self):
        known = {"partition": "known_test", "difficulty": ""}
        held = [{"partition": "unknown_test", "difficulty": category} for category in ("hard", "easy")]
        groups = difficulty_subsets([known, *held])
        self.assertEqual(groups, {"hard": [known, held[0]], "easy": [known, held[1]]})
