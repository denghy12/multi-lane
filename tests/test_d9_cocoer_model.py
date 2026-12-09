"""Controls for the frozen readout and the label-independent hidden-map objective."""
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from scripts.emotic.d9_cocoer_model import _hidden, fit_maps, make_maps


class WorkspaceControlTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(9)
        def draw(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.float64)
        self.model = SimpleNamespace(head_weights=draw(3, 5, 12), head_biases=draw(3, 5))
        self.prep = SimpleNamespace(aligned=draw(3, 3, 12), owners=torch.tensor([0, 1, 1]))
        self.face = torch.tensor([False, True, False])

    def test_affine_baseline_reads_exactly_the_original_coordinates(self):
        maps = make_maps(self.model, 'affine')
        h = self.prep.aligned
        torch.testing.assert_close(h, _hidden(maps, h), rtol=0, atol=0)
        for head in maps:
            torch.testing.assert_close(head[-1].weight, self.model.head_weights[0], rtol=0, atol=0)
            self.assertFalse(head[-1].weight.requires_grad)

    def test_distillation_first_step_uses_image_and_available_view_means(self):
        torch.set_num_threads(1)
        heads = make_maps(self.model, 'cocoer')
        x = self.prep.aligned
        z = _hidden(heads, x)
        hidden = (z-x).square().mean(2)
        logits = F.linear(z-x, self.model.head_weights[0]).square().mean(2)
        fitted, meta = fit_maps(self.model, self.prep, ['a','b'], self.face, smoke=True)
        def scalar(matrix):
            return float((matrix[0,:2].mean() + (matrix[1].mean() + matrix[2,:2].mean())/2)/2)
        self.assertAlmostEqual(meta['history'][0]['hidden_mse'], scalar(hidden), places=12)
        self.assertAlmostEqual(meta['history'][0]['logit_mse'], scalar(logits), places=12)
        for old, new in zip(heads, fitted):
            torch.testing.assert_close(old[-1].weight, new[-1].weight, rtol=0, atol=0)
            torch.testing.assert_close(old[-1].bias, new[-1].bias, rtol=0, atol=0)
        self.assertFalse(meta['labels_used'])


if __name__ == '__main__':
    unittest.main()
