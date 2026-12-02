from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.emotic.d9_cls_anchored_gate_model import AnchorGate


class AnchoredGateTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(38)
        self.weights = torch.randn(3, 5, 512, generator=generator, dtype=torch.float64)
        self.biases = torch.randn(3, 5, generator=generator, dtype=torch.float64)
        self.stage = SimpleNamespace(
            cls=torch.randn(5, 3, 512, generator=generator, dtype=torch.float64),
            roster_reliable=torch.tensor([True, False, False, True, True]),
            roster_inverse=torch.tensor([0, 0, 1, 1, 2]),
            score_rows=torch.tensor([0, 1, 2, 4]),
            inverse=torch.tensor([0, 0, 1, 2]),
            targets=torch.zeros(4, 5),
            image_ids=np.array(['image-1', 'image-2', 'image-3']),
        )

    def test_initial_static_gate_restores_original_fixed_mixture(self):
        gate = AnchorGate('static_channel', self.weights, self.biases).eval()
        with torch.no_grad():
            logits, base = gate(self.stage)
            torch.testing.assert_close(logits, gate.reference(self.stage), rtol=0, atol=1e-9)
            self.assertEqual(tuple(base.shape), (3, 3, 512))
            torch.testing.assert_close(base.sum(dim=1), torch.ones(3, 512, dtype=base.dtype))

    def test_reassigned_weights_keep_target_roster_mask_and_ignore_labels(self):
        gate = AnchorGate('fixed', self.weights, self.biases).eval()
        base = torch.tensor([[.60, .19, .21], [.66, .14, .20], [.61, .17, .22]], dtype=torch.float64)
        base = base[:, :, None].expand(3, 3, 512)
        modified = SimpleNamespace(**vars(self.stage))
        modified.cls = self.stage.cls.clone()
        modified.cls[~modified.roster_reliable, 2] = 1000
        modified.targets = 1 - self.stage.targets
        with torch.no_grad():
            logits, _ = gate(self.stage, gate_override=base)
            changed, _ = gate(modified, gate_override=base)
            torch.testing.assert_close(logits, changed, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
