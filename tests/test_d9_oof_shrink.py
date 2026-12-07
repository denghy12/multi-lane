import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from scripts.emotic.d9_oof_shrink_model import build
from scripts.emotic.d9_unrestricted_gate_model import build as free_gate


class ShrinkGateTest(unittest.TestCase):
    def test_post_mask_interpolation_and_gradients(self):
        rng = torch.Generator().manual_seed(21)
        normal = lambda *shape: torch.randn(*shape, dtype=torch.float64, generator=rng)
        weights, biases = normal(3, 3, 512), normal(3, 3)
        stage = SimpleNamespace(cls=normal(4, 3, 512), score_rows=torch.arange(4),
                                roster_reliable=torch.tensor([True, False, False, True]),
                                roster_inverse=torch.tensor([0, 0, 1, 2]), inverse=torch.tensor([0, 0, 1, 2]),
                                image_ids=['mixed', 'missing', 'present'])
        free_model = free_gate(weights, biases, variant='full_one')
        for alpha in (0., .25, 1.):
            model = build(weights, biases, alpha)
            for k, v in model.state_dict().items():
                torch.testing.assert_close(v, free_model.state_dict()[k], rtol=0, atol=0)
            prepared = model.prepare(stage)
            init_logits, raw = model(stage)
            torch.testing.assert_close(init_logits, prepared.reference, rtol=0, atol=1e-9)
            raw = normal(3, 3, 512).requires_grad_().softmax(1)
            eff = model.effective(raw[stage.inverse], stage.roster_reliable)
            self.assertTrue((eff[~stage.roster_reliable,2] == 0.).all())
            torch.testing.assert_close(eff.sum(1), torch.ones_like(eff[:, 0]))
            expected = F.linear((eff * prepared.aligned).sum(1), weights[0], biases[0])
            out = model._readout(prepared, raw)
            torch.testing.assert_close(out, expected, rtol=0, atol=1e-9)
            grad = torch.autograd.grad(out.sum(), raw)[0]
            free_grad = torch.autograd.grad(free_model._readout(prepared, raw).sum(), raw)[0]
            torch.testing.assert_close(grad, alpha * free_grad, rtol=0, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
