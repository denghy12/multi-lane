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


    def test_full_score_stays_one_while_auxiliaries_update_per_channel(self):
        model = build(self.weights, self.biases, variant='full_one')
        data = model.prepare(self.stage)
        model.fit_pca(data)
        inputs = model._input(data)
        n = len(self.stage.image_ids)
        gates, scores = model._gate(inputs, n)
        self.assertEqual(model.network[-1].out_features, 2 * 512)
        expected = torch.zeros_like(scores)
        expected[:, 0] = 1.
        torch.testing.assert_close(scores, expected, rtol=0, atol=0)
        base = expected.softmax(1)
        torch.testing.assert_close(gates, base)
        native = torch.einsum('nvd,vcd->nvc', self.stage.cls, self.weights) + self.biases
        per_person = torch.tensor([1., 0., 0.], dtype=torch.float64).repeat(4, 1)
        per_person[~self.stage.roster_reliable, 2] = -torch.inf
        expected_logits = (per_person.softmax(1).unsqueeze(2) * native).sum(1)
        logits, _ = model(self.stage)
        torch.testing.assert_close(logits, expected_logits, rtol=0, atol=1e-10)
        torch.testing.assert_close(data.reference, expected_logits, rtol=0, atol=1e-10)

        optimizer = torch.optim.AdamW(model.network.parameters(), lr=0.01)
        optimizer.zero_grad()
        logits.square().mean().backward()
        optimizer.step()
        updated_gates, updated_scores = model._gate(inputs, n)
        torch.testing.assert_close(updated_scores[:, 0], expected[:, 0], rtol=0, atol=0)
        for view in (1, 2):
            self.assertTrue(torch.any(updated_scores[:, view] != 0))
            self.assertGreater(updated_scores[:, view].std(dim=-1).max().item(), 0.)
        self.assertFalse(torch.allclose(updated_gates[:, 0], gates[:, 0]))

        with torch.no_grad():
            model.network[-1].weight.zero_()
            bias = model.network[-1].bias.view(2, 512)
            bias.zero_()
            bias[0, 0] = 12.
            bias[1, 1] = 12.
            gates, _ = model._gate(inputs, n)
            self.assertGreater(gates[:, 1, 0].min().item(), .999)
            self.assertGreater(gates[:, 2, 1].min().item(), .999)
            self.assertLess(gates[:, 0, 0].max().item(), .001)
            changed = SimpleNamespace(**vars(self.stage))
            changed.cls = self.stage.cls.clone()
            changed.cls[~self.stage.roster_reliable, 2] = 1e5
            expected_logits, expected_gate = model(self.stage)
            masked_logits, masked_gate = model(changed)
            torch.testing.assert_close(masked_logits, expected_logits, rtol=0, atol=0)
            torch.testing.assert_close(masked_gate, expected_gate, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
