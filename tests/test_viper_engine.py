import random
import tempfile
import unittest
from pathlib import Path

import torch
import numpy as np

from test_viper_model import fixture
from viper_osr.config import load_config, require_training_authorization
from viper_osr.engine import (
    TrainingProgress, atomic_write, capture_rng, checkpoint, exclusive_run, fit, initialize, optimize_batch,
    optimizer_and_scheduler, restore_checkpoint, stream_seed,
)


class EngineTests(unittest.TestCase):
    def test_profiles_and_explicit_ablation_flag(self):
        original = load_config("VIT-E01")
        foreground = load_config("VIT-E02")
        differences = {key for key in original if original[key] != foreground[key]}
        self.assertEqual(differences, {"condition", "experiment_id", "output"})
        for variant in ("ViPER-released-reference", "VIT-E01", "VIT-E02", "VIT-A01", "VIT-A02"):
            with self.assertRaisesRegex(PermissionError, "--authorize-training"):
                require_training_authorization(load_config(variant), False)
        for variant in ("VIT-A01", "VIT-A02"):
            cfg = load_config(variant)
            self.assertFalse(cfg["viper_enabled"])
            with self.assertRaisesRegex(PermissionError, "--authorize-ablation"):
                require_training_authorization(cfg, True)
            require_training_authorization(cfg, True, True)

    def test_five_distinct_trials_and_matched_initialization(self):
        seeds = {stream_seed(42, trial, "global") for trial in range(5)}
        self.assertEqual(len(seeds), 5)
        for trial in (0, 4):
            initialize(42, trial, torch.device("cpu"))
            expected = fixture()
            initialize(42, trial, torch.device("cpu"))
            actual = fixture()
            for a, b in zip(expected.parameters(), actual.parameters(), strict=True):
                torch.testing.assert_close(a, b)

    def test_epoch_checkpoint_state_restoration(self):
        device = torch.device("cpu")
        cfg = load_config("VIT-E01")
        streams = initialize(cfg["seed"], 2, device)
        model = fixture()
        optimizer, scheduler = optimizer_and_scheduler(model, cfg)
        batch = {"image": torch.randn(2, 3, 8, 8), "label": torch.tensor([0, 1])}
        optimize_batch(model, optimizer, batch, cfg, device, streams["permutation"])
        scheduler.step()
        run = {"class_mapping": {"a": 0, "b": 1, "c": 2}, "cfg": cfg}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            progress = TrainingProgress(1, 1, .5, [{"epoch": 1}])
            checkpoint(path, model, optimizer, scheduler, streams, device, run, progress)
            expected_rng = capture_rng(streams, device)
            expected_draws = (random.random(), np.random.rand(), torch.rand(1))
            expected_next = optimize_batch(model, optimizer, batch, cfg, device, streams["permutation"])
            sampler = torch.randperm(12, generator=streams["sampling"])
            restored = fixture()
            opt, sched = optimizer_and_scheduler(restored, cfg)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                restore_checkpoint(path, restored, opt, sched, streams, {})
            result = restore_checkpoint(path, restored, opt, sched, streams, run)
            self.assertEqual(result, progress)
            self.assertEqual(scheduler.state_dict(), sched.state_dict())
            state = capture_rng(streams, device)
            for k in expected_rng["streams"]:
                torch.testing.assert_close(state["streams"][k], expected_rng["streams"][k])
            self.assertEqual((random.random(), np.random.rand()), expected_draws[:2])
            torch.testing.assert_close(torch.rand(1), expected_draws[2])
            actual_next = optimize_batch(restored, opt, batch, cfg, device, streams["permutation"])
            self.assertEqual(actual_next, expected_next)
            torch.testing.assert_close(torch.randperm(12, generator=streams["sampling"]), sampler)
            for original, loaded in zip(model.parameters(), restored.parameters(), strict=True):
                torch.testing.assert_close(original, loaded, rtol=0, atol=0)

    def test_run_lock_rejects_concurrent_writers_and_releases(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with exclusive_run(out), self.assertRaisesRegex(PermissionError, "active writer"):
                with exclusive_run(out):
                    self.fail("Second writer unexpectedly acquired lock")
            with exclusive_run(out):
                self.assertTrue((out / "writer.lock").is_file())

    def test_atomic_write_preserves_valid_target_on_failure(self):
        def fail(stream):
            stream.write(b"incomplete")
            raise OSError("injected write failure")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "state"
            out.write_bytes(b"valid")
            with self.assertRaisesRegex(OSError, "injected"):
                atomic_write(out, fail)
            self.assertEqual(out.read_bytes(), b"valid")
            self.assertEqual(list(Path(tmp).iterdir()), [out])

    def test_benchmark_telemetry_persists_known_test_selection_and_resumes(self):
        cfg = {**load_config("ViPER-released-reference"), "epochs": 1, "batch_size": 2}
        device = torch.device("cpu")
        streams = initialize(223, 0, device)
        model = fixture()
        dataset = [{"image": torch.randn(3, 8, 8), "label": label} for label in (0, 1)]
        checks = []
        run = {"checkpoint_selection": "known_test_top1"}
        with tempfile.TemporaryDirectory() as tmp:
            before = lambda: checks.append(True)
            result = fit(model, dataset, dataset, cfg, device, streams, run, tmp,
                         before_epoch=before, report_epoch=True)
            self.assertEqual(len(checks), 1)
            self.assertIn("known_test_top1", result.history[0])
            self.assertNotIn("known_validation_top1", result.history[0])
            self.assertEqual(result.history[0]["weighted_oe"],
                             cfg["lambda_oe"] * result.history[0]["oe"])
            self.assertGreater(result.history[0]["samples_per_second"], 0)
            resumed = fit(model, dataset, dataset, cfg, device, streams, run, tmp,
                          resume=Path(tmp) / "latest.pt", before_epoch=before, report_epoch=True)
            self.assertEqual(len(checks), 1)
            self.assertEqual(result, resumed)
