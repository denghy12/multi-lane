from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.emotic import d9_cls_anchored_gate_model as old
from scripts.emotic import d9_pca_width_fit as study


class WidthTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(123)
        self.w = torch.randn(3, 5, 512, dtype=torch.float64, generator=g)
        self.b = torch.randn(3, 5, dtype=torch.float64, generator=g)
        n = 40
        rows = torch.arange(n)
        stage = SimpleNamespace(cls=torch.randn(n, 3, 512, dtype=torch.float64, generator=g),
                                roster_reliable=(rows % 3 != 0), roster_inverse=rows, score_rows=rows,
                                inverse=rows, image_ids=np.arange(n),
                                targets=(torch.rand(n, 5, generator=g) > .5).float())
        self.stage = stage
        self.p = old.AnchorGate('fixed', self.w, self.b).prepare(stage)
        self.center, self.basis, self.eigvals = study.shared_pca(self.p)

    def model(self, width):
        return study.initialize(width, self.w, self.b, self.center, self.basis)

    def test_full_basis_and_old_pca(self):
        model = self.model(32)
        model.fit_pca(self.p)
        torch.testing.assert_close(model.pca_center, self.center)
        torch.testing.assert_close(model.pca_basis, self.basis[:, :32])
        centered = self.p.image_means - self.center
        torch.testing.assert_close((centered @ self.basis) @ self.basis.T, centered, atol=1e-10, rtol=0)
        full = self.model(512)
        x = full._input(self.p)
        self.assertEqual(x.shape[1], 3 * 512 + 1)
        self.assertTrue((x[self.p.face_fraction == 0, 1024:-1] == 0).all())

    def test_widths_begin_with_equal_features_after_first_layer(self):
        base = self.model(32)
        reference = base.network[0](base._input(self.p))
        for width in (128, 512):
            model = self.model(width)
            torch.testing.assert_close(model.network[0](model._input(self.p)), reference)
            torch.testing.assert_close(base.channel_basis, model.channel_basis)
        trained = self.model(128)
        history = study.train_gate(trained, self.p, self.stage, 0, 3)
        self.assertEqual(len(history['bce_trace']), 3)
        self.assertGreater(trained.network[0].weight[:, 32:128].abs().max().item(), 0)
        torch.testing.assert_close(trained.head_weights, self.w)

    def test_replays_original_optimizer_path(self):
        steps = 3
        original, trace, _ = old._fit_path('image_channel', self.w, self.b, self.p,
                                          self.stage.targets.double(), (steps,))
        model = self.model(32)
        history = study.train_gate(model, self.p, self.stage, 0, steps)
        for key, value in original.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[key], atol=1e-11, rtol=0)
        np.testing.assert_allclose(trace, history['bce_trace'], atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
