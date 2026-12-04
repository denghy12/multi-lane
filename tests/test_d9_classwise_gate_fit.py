import math
import unittest

import torch

from scripts.emotic.d9_classwise_gate_fit import TEMPERATURE, classwise_loss


class ClassWiseLossTest(unittest.TestCase):
    def test_classwise_reference_excludes_one_sided_classes(self):
        scores = torch.tensor([[1.0, -0.3, 0.0], [-0.25, 1.2, 1.0], [0.75, 4.3, -1.3]],
                              dtype=torch.float64, requires_grad=True)
        positive = torch.tensor([[True, False, True], [False, False, False], [True, False, False]])
        eligible = positive.any(dim=0) & (~positive).any(dim=0)
        loss = classwise_loss(scores, positive, eligible)
        expected = []
        for column in [0, 2]:
            true = [float(scores[i, column].detach()) for i in range(len(scores)) if positive[i, column]]
            false = [float(scores[i, column].detach()) for i in range(len(scores)) if not positive[i, column]]
            odds = sum(math.exp(x) for x in false) * sum(math.exp(-x / TEMPERATURE) for x in true) ** TEMPERATURE
            expected.append(math.log1p(odds))
        self.assertAlmostEqual(float(loss.detach()), sum(expected) / len(expected))
        loss.backward()
        self.assertTrue((scores.grad[positive & eligible] < 0).all())
        self.assertTrue((scores.grad[(~positive) & eligible] > 0).all())
        torch.testing.assert_close(scores.grad[:, 1], torch.zeros_like(scores.grad[:, 1]), atol=0, rtol=0)

    def test_no_eligible_class_returns_a_differentiable_zero(self):
        scores = torch.tensor([[2.0, -1.0], [4.0, 5.0]], requires_grad=True)
        positive = torch.tensor([[True, False], [True, False]])
        result = classwise_loss(scores, positive, torch.tensor([False, False]))
        self.assertEqual(float(result.detach()), 0.0)
        result.backward()
        torch.testing.assert_close(scores.grad, torch.zeros_like(scores), atol=0, rtol=0)

    def test_only_within_class_score_gaps_matter(self):
        scores = torch.tensor([[-1000., -0.1], [0.0, 0.2], [1000., 0.7]],
                              dtype=torch.float64, requires_grad=True)
        positive = torch.tensor([[True, False], [False, True], [False, True]])
        eligible = torch.tensor([True, True])
        shifts = torch.tensor([10000., -10000.], dtype=scores.dtype)
        loss = classwise_loss(scores, positive, eligible)
        torch.testing.assert_close(loss, classwise_loss(scores + shifts, positive, eligible), atol=1e-9, rtol=0)
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())


if __name__ == '__main__':
    unittest.main()
