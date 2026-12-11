"""Check the feature direction against a direct gradient on an affine identity map."""
import unittest

import numpy as np
import torch

from scripts.emotic.d9_b_refine_predict import refine_features
from scripts.emotic.d9_cocoer_eight_update import corrected_features


class FeatureRefineGradientTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.h = rng.normal(size=(4, 3, 7))
        self.w = rng.normal(size=(3, 7))
        self.b = rng.normal(size=3)
        self.face = np.array([True, False, True, False])
        self.q = np.array([[.3, .31, .9], [.1, .55, .73], [0., .39, 1.], [.5, .27, .88]])

    def autograd_step(self, family):
        from torch.nn import functional as F
        out = self.h.copy()
        for i, views in enumerate(self.h):
            q = torch.tensor(self.q[i], dtype=torch.float64)
            for v, values in enumerate(views):
                if v == 2 and not self.face[i]:
                    continue
                x = torch.tensor(values)
                a = torch.eye(len(x), dtype=x.dtype, requires_grad=True)
                b = torch.zeros_like(x, requires_grad=True)
                logits = torch.tensor(self.w) @ (a @ x + b) + torch.tensor(self.b)
                if family == 'soft':
                    loss = F.binary_cross_entropy_with_logits(logits, q, reduction='sum')
                else:
                    y = (q.float() > np.float32(.3)).double()
                    gain = (q - .3).clamp(0., .7) / .7
                    weights = torch.where(y.bool(), gain * float(np.float32(1)/np.log(np.float32(2.2))),
                                          float(np.float32(.0001)))
                    if family == 'hard_equal':
                        weights = torch.ones_like(q)
                    elif family == 'hard':
                        weights = torch.where(y.bool(), torch.full_like(q, float(np.float32(1)/np.log(np.float32(2.2)))),
                                              torch.full_like(q, float(np.float32(.0001))))
                    loss = F.binary_cross_entropy_with_logits(logits, y, weight=weights, reduction='sum')
                da, db = torch.autograd.grad(loss, (a, b))
                out[i, v] = ((a.detach() - .003 * da) @ x - .003 * db).numpy()
        return out

    def test_affine_gradients_against_autograd(self):
        for family in ('soft', 'positive_conf', 'hard_equal', 'hard'):
            with self.subTest(family=family):
                observed = refine_features(self.h, self.w, self.b, self.q, self.face, family, .003)
                np.testing.assert_allclose(observed, self.autograd_step(family), rtol=1e-8, atol=1e-9)
                np.testing.assert_array_equal(observed[~self.face, 2], self.h[~self.face, 2])

    def test_direct_gradients_against_autograd(self):
        w, b = torch.tensor(self.w), torch.tensor(self.b)
        q = torch.tensor(self.q)
        hard = (q.float() > np.float32(.3)).double()
        pos_weight = float(np.float32(1) / np.log(np.float32(2.2)))
        neg_weight = float(np.float32(.0001))
        discrete_weight = torch.where(hard.bool(), torch.full_like(hard, pos_weight),
                                      torch.full_like(hard, neg_weight))[:, None]
        for family, target, weight in [('direct_soft', q, None), ('direct_hard_equal', hard, None),
                                       ('direct_hard', hard, discrete_weight)]:
            with self.subTest(family=family):
                x = torch.tensor(self.h, requires_grad=True)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    x @ w.T + b, target[:, None].expand(-1, 3, -1), weight=weight, reduction='sum')
                gradient, = torch.autograd.grad(loss, x)
                gradient[~self.face, 2] = 0.
                step = .003
                observed = refine_features(self.h, self.w, self.b, self.q, self.face, family, step)
                np.testing.assert_allclose(observed, (x - step * gradient).detach().numpy(), rtol=0, atol=1e-12)
                np.testing.assert_array_equal(observed[~self.face, 2], self.h[~self.face, 2])

    def test_hard_reference_and_zero_step(self):
        expected = corrected_features(self.h, self.w, self.b, self.q, self.face, inside_lr=.003)
        actual = refine_features(self.h, self.w, self.b, self.q, self.face, 'hard', .003)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        for family in ('hard', 'direct_hard', 'hard_equal', 'direct_hard_equal', 'soft', 'positive_conf'):
            unchanged = refine_features(self.h, self.w, self.b, self.q, self.face, family, 0.)
            np.testing.assert_array_equal(unchanged, self.h)
