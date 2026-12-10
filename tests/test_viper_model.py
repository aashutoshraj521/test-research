import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from timm.models.vision_transformer import VisionTransformer
from safetensors.torch import save_file

from viper_osr.model import PromptedViT, load_local_backbone, parameter_report, shuffled_positions


def fixture(mode="released", dropout=0):
    encoder = VisionTransformer(img_size=8, patch_size=4, embed_dim=16,
                                depth=2, num_heads=2, num_classes=3)
    return PromptedViT(encoder, prompt_tokens=2, prompt_dropout=dropout, position_mode=mode)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(28)

    def test_permutation_seed_shape_and_device(self):
        positions = torch.arange(42, dtype=torch.float64).view(1, 21, 2)
        first, second, third = [
            shuffled_positions(positions, generator=torch.Generator().manual_seed(seed), draws=2)
            for seed in (8, 8, 9)
        ]
        torch.testing.assert_close(first, second)
        self.assertFalse(torch.equal(first, third))
        self.assertEqual((first.shape, first.dtype, first.device),
                         (positions.shape, positions.dtype, positions.device))
        torch.testing.assert_close(first[:, :1], positions[:, :1])
        torch.testing.assert_close(first[:, 1:].sort(dim=1).values, positions[:, 1:])

    def test_two_draws_match_reference_rng_consumption(self):
        positions = torch.arange(10).reshape(1, 5, 2)
        rng = torch.Generator().manual_seed(5)
        first = torch.randperm(4, generator=rng)
        second = torch.randperm(4, generator=rng)
        expected = positions[:, torch.cat((torch.zeros(1, dtype=torch.long), first[second] + 1))]
        actual_rng = torch.Generator().manual_seed(5)
        torch.testing.assert_close(shuffled_positions(positions, draws=2, generator=actual_rng), expected)
        torch.testing.assert_close(rng.get_state(), actual_rng.get_state())

    def test_pixel_content_cls_and_parameter_invariants(self):
        images = torch.randn(2, 3, 8, 8)
        saved = images.clone()
        permutation = torch.tensor([2, 0, 3, 1])
        for mode in ("released", "paper"):
            with self.subTest(mode=mode):
                model = fixture(mode)
                enc = model.encoder
                positions = enc.pos_embed.clone()
                tokens = torch.cat((enc.cls_token.expand(2, -1, -1), enc.patch_embed(images)), 1)
                perturbed = model.position_tokens(images, permutation=permutation)
                expected = tokens + positions[:, [0, 3, 1, 4, 2]]
                if mode == "released":
                    expected = (tokens + positions) + positions[:, [0, 3, 1, 4, 2]]
                torch.testing.assert_close(perturbed, expected)
                clean = model.position_tokens(images)
                torch.testing.assert_close(perturbed[:, 0], clean[:, 0])
                torch.testing.assert_close(model.position_tokens(images, permutation=torch.arange(4)), clean)
                torch.testing.assert_close(enc.pos_embed, positions)
                torch.testing.assert_close(images, saved)
                with self.assertRaisesRegex(ValueError, "full patch permutation"):
                    model.position_tokens(images, permutation=torch.zeros(4, dtype=torch.long))

    def test_deep_insertion_features_and_counts(self):
        model = fixture()
        inputs = torch.ones(2, 3, 8, 8)
        first_input = model.position_tokens(inputs)
        seen = []
        hooks = [b.register_forward_pre_hook(lambda _m, args: seen.append(args[0].detach()))
                 for b in model.encoder.blocks]
        cls, patch = model.embeddings(inputs, permutation=torch.arange(4))
        for hook in hooks:
            hook.remove()
        torch.testing.assert_close(seen[0][:, 0], first_input[:, 0])
        torch.testing.assert_close(seen[0][:, 3:], first_input[:, 1:])
        for i, values in enumerate(seen):
            torch.testing.assert_close(values[:, 1:3], model.prompts[i].expand(2, -1, -1))
        self.assertEqual(cls.shape, (2, 16))
        self.assertEqual(patch.shape, (2, 4, 16))
        self.assertEqual(model(inputs).shape, (2, 3))
        report = parameter_report(model)
        self.assertEqual(report["trainable"], 2 * 2 * 16 + 17 * 3)
        self.assertEqual(report["total"], report["trainable"] + report["frozen"])
        self.assertLessEqual(model.prompts.abs().max(), math.sqrt(6 / (3 * 16 + 16)))

    def test_training_mode_and_ordinary_inference(self):
        model = fixture(dropout=0.5)
        self.assertFalse(model.encoder.training)
        self.assertTrue(model.prompt_dropout.training)
        model.eval()
        self.assertFalse(model.prompt_dropout.training)
        images = torch.randn(1, 3, 8, 8)
        state = torch.random.get_rng_state()
        with torch.inference_mode():
            expected = model.encoder.forward_head(model.forward_features(images))
            torch.testing.assert_close(model(images), expected)
        torch.testing.assert_close(torch.random.get_rng_state(), state)

    def test_local_safetensors_format(self):
        source, target = fixture().encoder, fixture().encoder
        state = {name: tensor for name, tensor in source.state_dict().items()
                 if not name.startswith("head.")}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.safetensors"
            save_file(state, path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            report = load_local_backbone(target, path, digest)
            self.assertEqual(report["sha256"], digest)
            self.assertEqual(report["discarded"], [])
            torch.testing.assert_close(target.patch_embed.proj.weight, source.patch_embed.proj.weight)

    def test_local_weights_and_key_validation(self):
        source = fixture().encoder
        target = fixture().encoder
        head = target.head.weight.detach().clone()
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "model.pt"
            torch.save(source.state_dict(), file)
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_local_backbone(target, file, "0" * 64)
            audit = load_local_backbone(target, file, digest)
            self.assertEqual(audit["discarded"], ["head.bias", "head.weight"])
            torch.testing.assert_close(target.head.weight, head)
            torch.testing.assert_close(target.pos_embed, source.pos_embed)
            state = source.state_dict()
            del state["pos_embed"]
            state["extra"] = torch.zeros(1)
            torch.save(state, file)
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "missing=.*pos_embed.*unexpected=.*extra"):
                load_local_backbone(target, file, digest)
