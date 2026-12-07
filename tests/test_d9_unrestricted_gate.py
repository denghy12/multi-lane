import unittest
from types import SimpleNamespace

import torch

from scripts.emotic.d9_unrestricted_gate_model import build


class UnrestrictedGateTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(19)
        self.weights = torch.randn(3, 3, 512, dtype=torch.float64, generator=rng)
        self.biases = torch.randn(3, 3, dtype=torch.float64, generator=rng)
        self.stage = SimpleNamespace(
            cls=torch.randn(4, 3, 512, dtype=torch.float64, generator=rng),
            roster_reliable=torch.tensor([True, False, False, True]),
            roster_inverse=torch.tensor([0, 0, 1, 2]),
            score_rows=torch.arange(4),
            inverse=torch.tensor([0, 0, 1, 2]),
            image_ids=['mixed', 'missing', 'present'],
        )
        self.model = build(self.weights, self.biases).eval()

    @torch.no_grad()
    def test_equal_initialization_matches_native_heads_for_each_person(self):
        logits, gate = self.model(self.stage)
        self.assertEqual(gate.shape, (3, 3, 512))
        torch.testing.assert_close(gate, torch.full_like(gate, 1 / 3), rtol=0, atol=1e-15)
        native = torch.einsum('nvd,vcd->nvc', self.stage.cls, self.weights) + self.biases
        expected = torch.where(self.stage.roster_reliable[:, None], native.mean(1), native[:, :2].mean(1))
        torch.testing.assert_close(logits, expected, rtol=0, atol=1e-10)

    @torch.no_grad()
    def test_unavailable_face_cannot_change_the_gate_or_any_persons_prediction(self):
        self.model.fit_pca(self.model.prepare(self.stage))
        rng = torch.Generator().manual_seed(53)
        self.model.network[-1].weight.normal_(generator=rng)
        modified = SimpleNamespace(**vars(self.stage))
        modified.cls = self.stage.cls.clone()
        modified.cls[~self.stage.roster_reliable, 2] = 1e6
        logits, gate = self.model(self.stage)
        other_logits, other_gate = self.model(modified)
        torch.testing.assert_close(other_gate, gate, rtol=0, atol=0)
        torch.testing.assert_close(other_logits, logits, rtol=0, atol=0)

    @torch.no_grad()
    def test_free_gate_can_prefer_different_views_in_adjacent_channels_and_in_different_images(self):
        channel_logits = self.model.network[-1].bias.view(3, 512)
        channel_logits[2, 0] = 9
        channel_logits[1, 1] = 9
        self.model.network[0].weight.zero_()
        self.model.network[0].bias.zero_()
        self.model.network[0].weight[0, -1] = 1  # Input includes the fraction of reliable faces per image.
        self.model.network[-1].weight[2, 0] = 9  # Full score at channel 2.
        _, gate = self.model(self.stage)
        self.assertGreater(gate[:, 2, 0].min().item(), 0.99)
        self.assertGreater(gate[:, 1, 1].min().item(), 0.99)
        self.assertGreater(gate[2, 0, 2].item(), 0.99)
        self.assertLess(gate[1, 0, 2].item(), 0.34)
        torch.testing.assert_close(gate.sum(dim=1), torch.ones_like(gate[:, 0]), rtol=0, atol=1e-14)


if __name__ == '__main__':
    unittest.main()
