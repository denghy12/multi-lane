from types import SimpleNamespace
import unittest

import torch

from scripts.emotic.d9_cls_anchor_model import AnchorFusion, DELTA_CAP


class AnchorCLSModelTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(12)
        self.weights = torch.randn(3, 5, 512, generator=generator, dtype=torch.float64)
        self.biases = torch.randn(3, 5, generator=generator, dtype=torch.float64)
        self.stage = SimpleNamespace(
            cls=torch.randn(3, 3, 512, generator=generator, dtype=torch.float64),
            roster_reliable=torch.tensor([True, False, True]),
        )

    def test_fused_feature_readout_reproduces_original_heads_at_initialization(self):
        model = AnchorFusion(self.weights, self.biases).eval()
        branch_logits = torch.einsum('nvd,vcd->nvc', self.stage.cls, self.weights) + self.biases
        mix = torch.tensor([[.64, .16, .20], [.80, .20, 0], [.64, .16, .20]], dtype=torch.float64)
        expected = (branch_logits * mix.unsqueeze(-1)).sum(dim=1)
        with torch.no_grad():
            for adapted in (False, True):
                torch.testing.assert_close(model(self.stage, adapted=adapted), expected, atol=1e-9, rtol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4136)

    def test_projection_change_is_bounded_and_invalid_face_is_ignored(self):
        model = AnchorFusion(self.weights, self.biases).eval()
        changed_cls = self.stage.cls.clone()
        changed_cls[1, 2] = 1000
        changed_stage = SimpleNamespace(cls=changed_cls, roster_reliable=self.stage.roster_reliable)
        with torch.no_grad():
            for adapter in model.auxiliary:
                adapter[0].weight.fill_(1)
                adapter[1].weight.fill_(1)
            norms = model.delta_norms(self.stage)
            self.assertGreater(norms.max().item(), 0)
            self.assertLessEqual(norms.max().item(), DELTA_CAP + 1e-12)
            self.assertEqual(norms[1, 1].item(), 0)
            torch.testing.assert_close(model(self.stage), model(changed_stage), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
