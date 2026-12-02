from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from scripts.emotic.d9_cls_anchored_gate_model import AnchorGate
from scripts.emotic.d9_cls_joint_readout_model import ResidualMLP, SMOKE_STEPS, fit_readout


class JointReadoutTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(53)
        self.weights = torch.randn(3, 5, 512, generator=rng, dtype=torch.float64) * .08
        self.biases = torch.randn(3, 5, generator=rng, dtype=torch.float64) * .08
        cls = F.normalize(torch.randn(5, 3, 512, generator=rng, dtype=torch.float64), dim=-1)
        self.stage = SimpleNamespace(cls=cls, roster_reliable=torch.tensor([True, False, True, False, True]),
                                     roster_inverse=torch.tensor([0, 0, 1, 1, 2]), score_rows=torch.tensor([0, 2, 3, 4]),
                                     inverse=torch.tensor([0, 1, 1, 2]), image_ids=['a', 'b', 'c'],
                                     targets=torch.arange(20).reshape(4, 5) % 2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            self.gate = AnchorGate('image_channel', self.weights, self.biases).eval()
        with torch.no_grad():
            self.gate.pca_basis[:32].copy_(torch.eye(32, dtype=torch.float64))

    def test_zero_residual_preserves_fused_scores_exactly(self):
        head = ResidualMLP(self.weights[0], self.biases[0])
        with torch.no_grad():
            prepared = self.gate.prepare(self.stage)
            old, weights = self.gate.forward_prepared(prepared)
            fused = self.gate.fused_features(prepared, weights)
            torch.testing.assert_close(head(fused), old, rtol=0, atol=0)

    def test_head_only_keeps_incumbent_gate_and_features_frozen(self):
        self.stage.cls.requires_grad_()
        previous = {name: value.clone() for name, value in self.gate.state_dict().items()}
        fitted, head, history = fit_readout(self.stage, self.gate, smoke=True)
        self.assertFalse(any(parameter.requires_grad for parameter in fitted.parameters()))
        self.assertIsNone(self.stage.cls.grad)
        self.assertEqual(len(history['bce']), SMOKE_STEPS)
        self.assertEqual(history['trainable_gate_parameters'], 0)
        self.assertTrue(all(value == 0 for value in history['gate_penalty']))
        self.assertGreater(head.residual[-1].weight.norm().item(), 0)
        for name, value in previous.items():
            self.assertTrue(torch.equal(fitted.state_dict()[name], value))
            self.assertTrue(torch.equal(self.gate.state_dict()[name], value))

    def test_joint_updates_gate_and_head_but_not_anchors_or_pca(self):
        previous = {name: value.clone() for name, value in self.gate.state_dict().items()}
        fitted, head, history = fit_readout(self.stage, self.gate, joint=True, smoke=True)
        params = set(dict(fitted.named_parameters()))
        self.assertGreater(history['trainable_gate_parameters'], 0)
        self.assertTrue(any(not torch.equal(fitted.state_dict()[name], previous[name]) for name in params))
        self.assertTrue(any(value > 0 for value in history['gate_penalty']))
        self.assertGreater(head.residual[-1].weight.norm().item(), 0)
        for name, value in previous.items():
            if name not in params:
                self.assertTrue(torch.equal(fitted.state_dict()[name], value))
            self.assertTrue(torch.equal(self.gate.state_dict()[name], value))
        self.assertTrue(torch.equal(head.base_weight, self.weights[0]))
        self.assertTrue(torch.equal(head.base_bias, self.biases[0]))


if __name__ == '__main__':
    unittest.main()
