"""Numerical checks for keeping each fold's scores in the deployment head frame."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from scripts.emotic.d9_cls_anchored_gate_model import AnchorGate
from scripts.emotic.d9_full_train_oof_fit import capture_rows, prepare_for_model


class FoldHeadFrameTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(38)
        self.full_heads = (torch.randn(3, 5, 512, generator=generator, dtype=torch.float64),
                           torch.randn(3, 5, generator=generator, dtype=torch.float64))
        self.fold_heads = (torch.randn(3, 5, 512, generator=generator, dtype=torch.float64),
                           torch.randn(3, 5, generator=generator, dtype=torch.float64))
        self.stage = SimpleNamespace(
            cls=torch.randn(5, 3, 512, generator=generator, dtype=torch.float64),
            roster_reliable=torch.tensor([True, False, False, True, True]),
            roster_inverse=torch.tensor([0, 0, 1, 1, 2]),
            score_rows=torch.tensor([0, 1, 2, 4]),
            reliable=torch.tensor([True, False, False, True]),
            inverse=torch.tensor([0, 0, 1, 2]),
            targets=torch.zeros(4, 5),
            image_ids=np.array(['image-1', 'image-2', 'image-3']),
            sample_ids=np.array(['a', 'b', 'c', 'e']),
            roster_ids=np.array(['a', 'b', 'c', 'd', 'e']),
            counts=np.array([2, 2, 1]),
        )
        self.reference = AnchorGate('fixed', *self.full_heads).eval()

    def test_full_model_uses_exact_legacy_projection(self):
        expected = self.reference.prepare(self.stage)
        actual = prepare_for_model(self.stage, self.reference, self.full_heads)
        for field, value in vars(expected).items():
            torch.testing.assert_close(value, getattr(actual, field), rtol=0, atol=0)

    def test_fold_scores_and_missing_face_match_native_heads(self):
        original_gate = AnchorGate('fixed', *self.fold_heads).eval()
        actual = prepare_for_model(self.stage, self.reference, self.fold_heads)
        raw = self.stage.cls[self.stage.score_rows].clone()
        raw[~self.stage.reliable, 2] = 0
        native = torch.stack([F.linear(raw[:, i], self.fold_heads[0][i], self.fold_heads[1][i])
                              for i in range(3)], dim=1)
        aligned_logits = F.linear(actual.aligned, *tuple(head[0] for head in self.full_heads))
        torch.testing.assert_close(aligned_logits, native, rtol=0, atol=1e-9)
        combined, _ = self.reference.forward_prepared(actual)
        torch.testing.assert_close(combined, original_gate.reference(self.stage), rtol=0, atol=1e-9)
        projector = self.reference.full_pseudoinverse @ self.reference.head_weights[0]
        residual = actual.aligned - raw
        torch.testing.assert_close(residual @ projector, residual, rtol=0, atol=1e-9)
        torch.testing.assert_close(actual.image_means, original_gate.prepare(self.stage).image_means, rtol=0, atol=0)

    def test_aligns_scored_rows_by_id_and_rejects_label_changes(self):
        shuffled = SimpleNamespace(**vars(self.stage))
        order = [3, 1, 0, 2]
        for name in ('score_rows', 'sample_ids', 'reliable', 'inverse', 'targets'):
            setattr(shuffled, name, getattr(shuffled, name)[order])
        images, master, source = capture_rows(self.stage, shuffled, np.array([0, 2]))
        np.testing.assert_array_equal(images, [0, 2])
        np.testing.assert_array_equal(master, [0, 1, 3])
        np.testing.assert_array_equal(source, [2, 1, 0])
        shuffled.targets[0, 0] = 1
        with self.assertRaises(AssertionError):
            capture_rows(self.stage, shuffled, np.array([0, 2]))


if __name__ == '__main__':
    unittest.main()
