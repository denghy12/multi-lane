from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from scripts.emotic.d9_cls_readout_factorial_model import (
    BIAS_CAP, SMOKE_STEPS, WEIGHT_ROW_FRACTION, ResidualHead, fit_head,
)


class FactorialReadoutTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(17)
        self.weight = torch.randn(5, 512, generator=generator, dtype=torch.float64) * 0.08
        self.bias = torch.randn(5, generator=generator, dtype=torch.float64) * 0.08
        self.features = torch.randn(6, 512, generator=generator, dtype=torch.float64) * 0.08

    def test_zero_residual_is_exact_native_readout(self):
        head = ResidualHead(self.weight, self.bias)
        torch.testing.assert_close(head(self.features), F.linear(self.features, self.weight, self.bias),
                                   rtol=0, atol=0)

    def test_project_caps_per_class_and_handles_zero_base_row(self):
        weight = self.weight.clone()
        weight[-1].zero_()
        head = ResidualHead(weight, self.bias)
        with torch.no_grad():
            head.delta_weight.fill_(7.)
            head.delta_bias.copy_(torch.tensor([2., -2., 0.1, -0.1, 0.], dtype=torch.float64))
        head.project_residuals()
        torch.testing.assert_close(head.delta_weight.norm(dim=1), WEIGHT_ROW_FRACTION * weight.norm(dim=1))
        torch.testing.assert_close(head.delta_bias, torch.tensor([BIAS_CAP, -BIAS_CAP, .1, -.1, 0.],
                                                                 dtype=torch.float64))
        torch.testing.assert_close(head.base_weight, weight, rtol=0, atol=0)
        torch.testing.assert_close(head.base_bias, self.bias, rtol=0, atol=0)

    def test_train_updates_only_head_residual_on_fixed_features(self):
        stage = SimpleNamespace(targets=torch.arange(30).view(6, 5) % 2,
                                inverse=torch.tensor([0, 0, 1, 2, 2, 2]), image_ids=['a', 'b', 'c'])
        before = self.features.clone()
        features = self.features.requires_grad_()
        head, stats = fit_head(features, stage, self.weight, self.bias, smoke=True)
        self.assertEqual(set(dict(head.named_parameters())), {'delta_weight', 'delta_bias'})
        self.assertEqual(len(stats['bce']), SMOKE_STEPS)
        self.assertEqual(stats['trainable_parameters'], 5 * 513)
        self.assertGreater(head.delta_weight.norm().item(), 0)
        self.assertTrue((head.delta_weight.norm(dim=1) <= head.weight_row_caps + 1e-12).all())
        self.assertTrue((head.delta_bias.abs() <= BIAS_CAP).all())
        torch.testing.assert_close(head.base_weight, self.weight, rtol=0, atol=0)
        torch.testing.assert_close(head.base_bias, self.bias, rtol=0, atol=0)
        self.assertIsNone(features.grad)
        torch.testing.assert_close(self.features, before, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
