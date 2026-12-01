import unittest
from types import SimpleNamespace

import torch

from scripts.emotic.d9_cls_channel_model import MODES, Fusion


class TaskCLSChannelFusionTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(9)
        self.stage = SimpleNamespace(
            cls=torch.randn(5, 3, 512, generator=generator),
            roster_reliable=torch.tensor([True, False, False, True, True]),
            roster_inverse=torch.tensor([0, 0, 1, 2, 2]),
            image_ids=['mixed', 'missing', 'reliable'],
        )

    def test_base_gate_is_per_original_and_normalized_per_dimension(self):
        model = Fusion('image_channel').eval()
        with torch.no_grad():
            logits, base = model(self.stage)
        self.assertEqual(tuple(logits.shape), (5, 5))
        self.assertEqual(tuple(base.shape), (3, 3, 64))
        torch.testing.assert_close(base.sum(dim=1), torch.ones(3, 64))

    def test_missing_face_embedding_does_not_affect_own_or_other_people(self):
        changed = SimpleNamespace(**vars(self.stage))
        changed.cls = self.stage.cls.clone()
        changed.cls[~changed.roster_reliable, 2] = 1e6
        for mode in MODES:
            with self.subTest(mode=mode), torch.no_grad():
                model = Fusion(mode).eval()
                original, original_base = model(self.stage)
                replaced, replaced_base = model(changed)
                torch.testing.assert_close(original, replaced, atol=0, rtol=0)
                if original_base is not None:
                    torch.testing.assert_close(original_base, replaced_base, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
