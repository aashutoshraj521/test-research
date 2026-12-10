import unittest

import numpy as np
import torch
from torch import nn

from scripts.run_viper_benchmark import evaluate
from scripts.viper_benchmark_data import BenchmarkDataset, Split, class_split, cohort_indices


class BenchmarkTests(unittest.TestCase):
    def test_released_cap_and_classifier_label_order(self):
        rows = cohort_indices([4, 1, 0, 1, 4, 4, 1], [1, 4], limit=2)
        self.assertEqual(rows, [(0, 1), (1, 0), (3, 0), (4, 1)])
        with self.assertRaises(ValueError):
            cohort_indices([0, 1], [0, 1], limit=2)

    def test_cifar_plus_uses_two_class_namespaces(self):
        splits = {"cifar100": [[0, 1, 8, 9]] * 5, "cifarplus10": [list(range(10))] * 5}
        self.assertEqual(class_split(splits, "cifarplus10", 0),
                         ([0, 1, 8, 9], list(range(10))))
        with self.assertRaises(ValueError):
            class_split(splits, "cifarplus10", 5)

    def test_dataset_returns_release_transform_and_unknown_label(self):
        cfg = {"resolution": 224, "input_policy": "released_cifar10",
               "mean": (0.25, 0.5, 0.75), "std": (0.5, 0.5, 0.5)}
        rgb = np.zeros((2, 3, 32, 32), dtype=np.uint8)
        rgb[1] = 255
        split = Split("cifar10", "test", ["a", "b"], [0, 1], rgb)
        dataset = BenchmarkDataset(split, [(1, 0)], cfg, unknown=True)
        row = dataset[0]
        self.assertEqual((row["label"], row["class_id"], row["sample_id"]), (-1, 1, "cifar10:test:1"))
        self.assertEqual(tuple(row["image"].shape), (3, 224, 224))
        torch.testing.assert_close(row["image"][:, 0, 0], torch.tensor([1.5, 1, 0.5]))

    def test_release_metric_evidence_uses_raw_logits_and_known_orientation(self):
        rows = [
            {"sample_id": "known:a", "label": 0, "class_id": 0, "image": torch.tensor([3., 0.])},
            {"sample_id": "known:b", "label": 1, "class_id": 1, "image": torch.tensor([0., 3.])},
            {"sample_id": "unknown:c", "label": -1, "class_id": 2, "image": torch.tensor([0., 0.])},
        ]
        report = evaluate(nn.Identity(), [rows[:2], rows[2:]], {"eval_batch_size": 2, "temperature": 20},
                          torch.device("cpu"), [0, 1])
        self.assertEqual(report["unknown_detection"]["auroc"], 1.0)
        self.assertEqual(report["unknown_detection"]["oscr"], 1.0)
        self.assertEqual(report["rows"][0]["logits"], [3.0, 0.0])
        self.assertIn("released_test_swept_macro_f1", report["unknown_detection"])
