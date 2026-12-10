import math
import unittest

import torch
from torch.nn import functional as F

from test_viper_model import fixture
from viper_osr.objective import outlier_loss, training_objective


class LossTests(unittest.TestCase):
    def test_paper_reduction_matches_hand_calculation(self):
        probabilities = torch.tensor([[0.5, 0.25, 0.25], [1/3, 1/3, 1/3]])
        expected = ((0.5 - 1/3) ** 2 + 2 * (0.25 - 1/3) ** 2) / 2
        self.assertAlmostEqual(outlier_loss(probabilities.log(), "paper_squared").item(), expected)
        self.assertAlmostEqual(outlier_loss(torch.ones(4, 5), "paper_squared").item(), 0)

    def test_released_reduction_matches_soft_targets(self):
        logits = torch.tensor([[4., 1., -8.], [0., 0., 0.]])
        torch.testing.assert_close(outlier_loss(logits, "released_uniform_ce"),
                                   F.cross_entropy(logits, torch.full_like(logits, 1/3)))
        self.assertAlmostEqual(outlier_loss(torch.ones(3, 4), "released_uniform_ce").item(), math.log(4))

    def test_large_logits_finite(self):
        for mode in ("released_uniform_ce", "paper_squared"):
            logits = torch.tensor([[-10000., 10000.]], dtype=torch.float16, requires_grad=True)
            loss = outlier_loss(logits, mode)
            self.assertTrue(torch.isfinite(loss).item())
            self.assertGreater(loss.item(), 0)
            loss.backward()
            self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_shared_model_two_passes_and_gradients(self):
        for mode in ("released_uniform_ce", "paper_squared"):
            model = fixture()
            images = torch.randn(2, 3, 8, 8)
            labels = torch.tensor([0, 2])
            frozen = model.encoder.pos_embed.detach().clone()
            calls = []
            handle = model.register_forward_pre_hook(
                lambda module, _args, kwargs: calls.append((id(module), kwargs.get("shuffle", False))),
                with_kwargs=True,
            )
            losses = training_objective(model, images, labels, enabled=True, weight=.5, mode=mode)
            handle.remove()
            self.assertEqual(calls, [(id(model), False), (id(model), True)])
            torch.testing.assert_close(losses.total, losses.ce + .5 * losses.oe)
            oe_grads = torch.autograd.grad(losses.oe, (model.prompts, model.encoder.head.weight),
                                           retain_graph=True)
            self.assertTrue(all(torch.count_nonzero(g).item() for g in oe_grads))
            losses.total.backward()
            for param in model.parameters():
                self.assertEqual(param.grad is not None, param.requires_grad)
            torch.testing.assert_close(model.encoder.pos_embed, frozen)

    def test_disabled_skips_permutation_and_is_ce(self):
        model = torch.nn.Linear(3, 3)
        labels = torch.tensor([0, 1])
        images = torch.ones(2, 3)
        for enabled, weight in ((False, 0.5), (True, 0)):
            result = training_objective(
                model, images, labels, enabled=enabled, weight=weight, mode="paper_squared",
            )
            torch.testing.assert_close(result.total, F.cross_entropy(model(images), labels))
            self.assertEqual(result.oe.item(), 0)
        with self.assertRaisesRegex(TypeError, "patch-position"):
            training_objective(model, images, labels, enabled=True, weight=.5, mode="paper_squared")
