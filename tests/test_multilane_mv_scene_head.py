import unittest

import torch

from scripts.emotic.mv_scene_head import feature_mean, select_lanes


class TestFeatureFusion(unittest.TestCase):
    def test_average_and_missing(self):
        s = torch.tensor([[[1., 0.]], [[1., 0.]]])
        b = torch.tensor([[[0., 1.]], [[0., 1.]]])
        f = torch.tensor([[[-1., 0.]], [[float('nan'), 1.]]])
        out = feature_mean(s, b, f, torch.tensor([True, False]))
        torch.testing.assert_close(out, torch.tensor([[[0., 1./3]], [[.5, .5]]]))

    def test_scene_bias_once_and_distinct_heads(self):
        x = [torch.tensor([[[v]]]) for v in [1., 2., 6.]]
        mask = torch.tensor([True])
        actual = 2 * feature_mean(*x, mask) + 1
        self.assertEqual(actual.item(), 7.)
        torch.testing.assert_close(actual, feature_mean(*(2*h+1 for h in x), mask))
        self.assertNotEqual(actual.item(), feature_mean(2*x[0]+1,x[1],-x[2],mask).item())

    def test_only_the_responsible_lane(self):
        scores = torch.tensor([[[1., 2., 3.], [4., 5., 6.]]])
        mask = torch.tensor([[True, True, False], [False, False, True]])
        torch.testing.assert_close(select_lanes(scores, mask), torch.tensor([[1., 2., 6.]]))
        with self.assertRaises(ValueError):
            select_lanes(scores, torch.ones_like(mask))
