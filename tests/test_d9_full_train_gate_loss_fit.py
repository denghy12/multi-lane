import unittest

import numpy as np
import torch
from torch.nn import functional as F

from scripts.emotic.d9_full_train_gate_loss_fit import (
    asymmetric_elements, balanced_factors, fixed_order_guard, guard_pairs,
)


class FullTrainGateLossTests(unittest.TestCase):
    def test_asl_without_focusing_or_clipping_equals_bce(self):
        labels = torch.tensor([[1., 0.], [0., 1.]], dtype=torch.float64)
        z = torch.tensor([[-100., 100.], [-1.7, .9]], dtype=torch.float64, requires_grad=True)
        bce = F.binary_cross_entropy_with_logits(z, labels, reduction='none')
        asl = asymmetric_elements(z, labels, gamma_neg=0., clip=0.)
        torch.testing.assert_close(asl, bce, rtol=0., atol=1e-15)
        grad_bce, = torch.autograd.grad(bce.sum(), z)
        grad_asl, = torch.autograd.grad(asl.sum(), z)
        torch.testing.assert_close(grad_asl, grad_bce, rtol=0., atol=1e-15)

    def test_focal_weight_is_detached_and_already_low_negative_is_zero(self):
        p = torch.tensor([.02, .5, .5], dtype=torch.float64)
        z = torch.logit(p).requires_grad_()
        targets = torch.tensor([0., 0., 1.], dtype=torch.float64)
        terms = asymmetric_elements(z, targets, gamma_neg=2.)
        gradient, = torch.autograd.grad(terms.sum(), z)
        expected = torch.tensor([0., (.45 ** 2) * .25 / .55, -.5], dtype=torch.float64)
        torch.testing.assert_close(gradient, expected, rtol=0., atol=1e-15)
        self.assertEqual(terms[0].item(), 0.)

    def test_balanced_factors_preserve_train_mass_in_each_class(self):
        targets = torch.tensor([[1., 1.], [1., 0.], [1., 0.], [0., 0.]], dtype=torch.float64)
        # Rows one and two are on the same original. Total mass per image is 1/3.
        row_weights = torch.tensor([1/3, 1/6, 1/6, 1/3], dtype=torch.float64)
        negative, positive = balanced_factors(targets, row_weights)
        weighted_mass = torch.where(targets.bool(), positive, negative)
        mass = (weighted_mass * row_weights[:, None]).sum(0)
        torch.testing.assert_close(mass, torch.ones_like(mass), rtol=0., atol=1e-15)
        self.assertGreater(negative[0], positive[0])
        self.assertGreater(positive[1], negative[1])

    def test_guard_find_nearest_negatives_from_other_images_only(self):
        scores = torch.tensor([[.8], [.7], [.7], [.6], [.79], [.9], [.8]], dtype=torch.float64)
        labels = torch.tensor([[1.], [0.], [0.], [0.], [0.], [0.], [0.]], dtype=torch.float64)
        images = torch.tensor([0, 1, 2, 3, 0, 4, 5])
        ids = np.array(['p', 'z', 'b', 'a', 'same', 'higher', 'tie'])
        pairs = guard_pairs(scores, labels, images, ids, max_neighbors=2)
        torch.testing.assert_close(pairs[0], torch.tensor([[0, 2, 0], [0, 1, 0]]))
        torch.testing.assert_close(pairs[1], torch.full((2,), .05, dtype=torch.float64))
        values = scores.clone().requires_grad_()
        baseline, fraction = fixed_order_guard(values, pairs)
        self.assertEqual(float(baseline.detach()), 0.)
        self.assertEqual(float(fraction), 0.)
        grad, = torch.autograd.grad(baseline, values)
        torch.testing.assert_close(grad, torch.zeros_like(grad))

        moved = scores.clone()
        moved[0] = .69
        moved.requires_grad_()
        penalty, fraction = fixed_order_guard(moved, pairs)
        self.assertAlmostEqual(penalty.item(), .06)
        self.assertEqual(float(fraction), 1.)
        grad, = torch.autograd.grad(penalty, moved)
        torch.testing.assert_close(grad[:, 0], torch.tensor([-1., .5, .5, 0., 0., 0., 0.],
                                                              dtype=torch.float64))


if __name__ == '__main__':
    unittest.main()
