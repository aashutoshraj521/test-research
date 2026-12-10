import unittest

import torch
import numpy as np
from scipy.stats import mannwhitneyu

from viper_osr.metrics import (
    calibration_threshold, evaluate_test_rows, known_classification, knownness, predict_rows,
    unknown_detection,
)


class MetricTests(unittest.TestCase):
    def detection(self, scores, predictions=(0, 1, 0, 1), threshold=.5):
        return unknown_detection(scores, [0, 1, -1, -1], predictions, 2, threshold=threshold)

    def test_perfect_detection(self):
        result = self.detection([.95, .75, .25, .05])
        for name in ("auroc", "oscr", "tnr_at_95_tpr", "auin", "auout", "open_macro_f1",
                     "balanced_detection_accuracy_test_optimum"):
            self.assertEqual(result[name], 1, name)
        self.assertEqual(result["fpr_at_95_tpr"], 0)
        self.assertEqual(result["open_confusion_matrix"], [[1, 0, 0], [0, 1, 0], [0, 0, 2]])

    def test_reversed_and_tied_scores(self):
        reversed_ = self.detection([.05, .25, .75, .95])
        for name in ("auroc", "oscr", "tnr_at_95_tpr"):
            self.assertEqual(reversed_[name], 0)
        self.assertEqual(reversed_["fpr_at_95_tpr"], 1)
        tied = self.detection([.5] * 4)
        self.assertEqual(tied["auroc"], .5)
        self.assertEqual(tied["oscr"], .5)
        self.assertEqual(tied["auin"], .75)
        self.assertEqual(tied["auout"], .75)

    def test_oscr_requires_correct_closed_set_prediction(self):
        result = self.detection([.95, .75, .25, .05], predictions=(1, 1, 0, 1))
        self.assertEqual(result["auroc"], 1)
        self.assertEqual(result["oscr"], .5)
        self.assertAlmostEqual(result["open_macro_f1"], (0 + 2/3 + 1)/3)
        self.assertEqual(1 - result["fpr_at_95_tpr"], result["tnr_at_95_tpr"])

    def test_auroc_cross_check_mann_whitney_with_ties(self):
        for scores in ([.6, .4, .4, .2], [.1, .1, .9, .5], [.9, .1, .3, .4]):
            expected = mannwhitneyu(scores[:2], scores[2:]).statistic / 4
            self.assertAlmostEqual(self.detection(scores)["auroc"], expected)

    def test_score_modes_and_orientation(self):
        logits = torch.tensor([[3., 1., 0.], [.1, .1, .1]])
        torch.testing.assert_close(knownness(logits), (logits / 20).softmax(-1).amax(-1))
        torch.testing.assert_close(knownness(logits, "mls"), torch.tensor([3., .1]))
        torch.testing.assert_close(knownness(logits, "msp"), logits.softmax(-1).amax(-1))
        torch.testing.assert_close(knownness(logits, "energy", 3), 3 * (logits/3).logsumexp(-1))
        for name in ("released_msp", "mls", "msp", "energy"):
            self.assertGreater(*knownness(logits, name).tolist())

    def test_calibration_acceptance_and_leakage_gate(self):
        rows = [{"score": score, "label": 0, "partition": "known_validation"}
                for score in [.1, .3, .3, .8]]
        self.assertEqual(calibration_threshold(rows, .75), .3)
        self.assertEqual(calibration_threshold(rows, .95), .1)
        with self.assertRaisesRegex(ValueError, "known validation"):
            calibration_threshold(rows + [{"score": .99, "label": 0, "partition": "known_test"}])
        with self.assertRaisesRegex(ValueError, "final test"):
            evaluate_test_rows(rows, 2, .5)

    def test_clean_predictions_and_reference_descriptive_metrics(self):
        class Echo(torch.nn.Module):
            def forward(self, input_):
                if self.training or torch.is_grad_enabled():
                    raise AssertionError("Evaluation expected clean inference mode")
                return input_

        batch = {
            "image": torch.tensor([[3., 0.], [0., 2.], [.1, 0.], [.2, 0.]]),
            "label": torch.tensor([0, 1, -1, -1]),
            "instance_id": ["a0", "b0", "c0", "d0"], "source_image_id": list("abcd"),
            "source_split": ["validation"] * 4, "wnid": list("abcd"),
            "box_idx": torch.zeros(4, dtype=torch.long),
            "partition": ["known_test", "known_test", "unknown_test", "unknown_test"],
            "condition": ["foreground"] * 4, "difficulty": ["", "", "hard", "easy"],
        }
        rows = predict_rows(Echo(), [batch], torch.device("cpu"), score="mls", temperature=20)
        self.assertEqual(rows[1]["top_classes"], [1, 0])
        self.assertEqual(rows[2]["instance_id"], "c0")
        result = evaluate_test_rows(rows, 2, 1.0, reference=True)
        self.assertEqual(result["known_classification"]["top1"], 1)
        self.assertEqual(result["unknown_detection"]["oscr"], 1)
        self.assertEqual(result["unknown_detection"]["released_oscr_without_final_endpoint"], .5)

    def test_closed_class_metrics_top5_and_missing_class(self):
        scores = np.array([[8, 7, 6, 5, 4, 3], [8, 7, 6, 5, 4, 3]])
        result = known_classification(scores, [0, 4])
        self.assertEqual(result["top1"], .5)
        self.assertEqual(result["top5"], 1)
        self.assertEqual(result["per_class_accuracy"], [1., None, None, None, 0., None])
        self.assertAlmostEqual(result["macro_f1"], 1/3)
        self.assertIsNone(known_classification(scores[:, :2], [0, 1])["top5"])
