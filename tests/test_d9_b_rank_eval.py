import unittest

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from scripts.emotic.d9_b_rank_eval import task_gains
from scripts.emotic.d9_b_refine_predict import refine_features


class WeightedFeatureTest(unittest.TestCase):
    def test_gain_scales_each_loss_before_feature_gradient(self):
        rng = np.random.default_rng(1)
        h = rng.normal(size=(2, 3, 4))
        w, b = rng.normal(size=(3, 4)), rng.normal(size=3)
        q, face = rng.uniform(size=(2, 3)), np.array([False, True])
        gain = np.array([.1, 0., .85])
        args = h, w, b, q, face, 'soft', .001
        out = refine_features(*args, class_gain=gain)
        np.testing.assert_array_equal(refine_features(*args, class_gain=np.ones(3)), refine_features(*args))
        np.testing.assert_array_equal(refine_features(*args, class_gain=np.zeros(3)), h)
        for i, views in enumerate(h):
            for v, row in enumerate(views):
                if v == 2 and not face[i]:
                    np.testing.assert_array_equal(out[i, v], row)
                    continue
                x = torch.tensor(row)
                a = torch.eye(4, dtype=x.dtype, requires_grad=True)
                c = torch.zeros_like(x, requires_grad=True)
                logits = torch.tensor(w) @ (a @ x + c) + torch.tensor(b)
                loss = binary_cross_entropy_with_logits(logits, torch.tensor(q[i]),
                                                        weight=torch.tensor(gain), reduction='sum')
                da, dc = torch.autograd.grad(loss, (a, c))
                expected = ((a.detach() - .001 * da) @ x - .001 * dc).numpy()
                np.testing.assert_allclose(out[i, v], expected, rtol=0., atol=1e-12)

    def test_head_mean_uses_equal_class_weight(self):
        gains = [[0., 1., 1., .5, .5]] + [[.1, .2, .3]] * 7
        groups = task_gains(dict(protocol='b5c3', gains=gains))
        self.assertEqual(groups['rank'], groups['conditional_mean'])
        np.testing.assert_allclose(groups['head_shrink'][0], [.6] * 5)
        np.testing.assert_allclose(groups['head_shrink'][1], [.2] * 3)
