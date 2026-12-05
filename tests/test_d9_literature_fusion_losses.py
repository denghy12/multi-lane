import math
import unittest

import torch

from scripts.emotic.d9_literature_fusion_losses import literature_objective


TARGETS = torch.tensor([[1, 0], [0, 1], [0, 1], [0, 0]], dtype=torch.float64)


class LiteratureFusionLossTests(unittest.TestCase):
    def test_distribution_balanced_matches_released_coco_formula_and_gradient(self):
        logits = torch.tensor([[0.6, -1.3], [0.1, 0.3], [-0.2, -0.7], [1.1, -0.4]],
                              dtype=torch.float64, requires_grad=True)
        loss, config = literature_objective("db", TARGETS)

        positives = [1, 2]
        expected_rows = []
        for i, row in enumerate(TARGETS.tolist()):
            repeat_rate = sum(y / n for y, n in zip(row, positives))
            expected_row = []
            for j, (y, n) in enumerate(zip(row, positives)):
                ratio = 1 / (n * repeat_rate) if repeat_rate else math.inf
                weight = 0.1 + 1 / (1 + math.exp(-10 * (ratio - 0.2)))
                z = logits[i, j] - 0.05 / 2 * math.log(4 / n - 1)
                if y == 0:
                    z = z * 2
                    weight /= 2
                pt = z.sigmoid() if y else (-z).sigmoid()
                expected_row.append(2 * weight * (1 - pt).square() * (-pt.log()))
            expected_rows.append(torch.stack(expected_row))
        expected = torch.stack(expected_rows)

        actual = loss(logits)
        torch.testing.assert_close(actual, expected)
        actual_grad, = torch.autograd.grad(actual.sum(), logits)
        expected_grad, = torch.autograd.grad(expected.sum(), logits)
        torch.testing.assert_close(actual_grad, expected_grad)
        assert config["class_positives"] == [1, 2]
        assert config["class_negatives"] == [3, 2]
        assert config["all_negative_rows"] == 1
        assert config["effective_bias_scale"] == 0.025


    def test_hill_matches_author_defaults_and_keeps_focal_derivative(self):
        logits = torch.tensor([[0.6, -1.3], [0.1, 0.3], [-0.2, -0.7], [1.1, -0.4]],
                              dtype=torch.float64, requires_grad=True)
        loss, config = literature_objective("hill", TARGETS)
        pos = (logits - 1).sigmoid()
        neg = logits.sigmoid()
        expected = -(pos.log() * TARGETS - (1 - TARGETS) * (1.5 - neg) * neg.square())
        expected = expected * ((1 - pos) * TARGETS + (1 - TARGETS)).square()

        actual = loss(logits)
        torch.testing.assert_close(actual, expected)
        actual_grad, = torch.autograd.grad(actual.sum(), logits)
        expected_grad, = torch.autograd.grad(expected.sum(), logits)
        torch.testing.assert_close(actual_grad, expected_grad)
        assert config == {"lambda": 1.5, "margin": 1.0, "gamma": 2.0}


    def assert_finite_extreme_logits_and_gradients(self, method):
        logits = torch.tensor([[1000, -1000], [1000, -1000], [-1000, 1000], [1000, 1000]],
                              dtype=torch.float64, requires_grad=True)
        loss, _ = literature_objective(method, TARGETS)
        values = loss(logits)
        assert values.shape == logits.shape
        assert values.isfinite().all()
        values.sum().backward()
        assert logits.grad.isfinite().all()


    def test_db_has_finite_extreme_logits_and_gradients(self):
        self.assert_finite_extreme_logits_and_gradients("db")


    def test_hill_has_finite_extreme_logits_and_gradients(self):
        self.assert_finite_extreme_logits_and_gradients("hill")


    def test_distribution_balanced_rejects_degenerate_train_frequency(self):
        with self.assertRaisesRegex(ValueError, "positive and negative TRAIN"):
            literature_objective("db", torch.tensor([[0, 1], [0, 0]]))
