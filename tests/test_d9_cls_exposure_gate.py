from types import SimpleNamespace
import unittest

import torch

from scripts.emotic.d9_cls_exposure_gate import make_gate


class ExposureGateTest(unittest.TestCase):
    def test_visible_route_only_weights_row_space_and_preserves_start(self):
        rng = torch.Generator().manual_seed(88)
        heads = tuple(torch.randn(shape, generator=rng, dtype=torch.float64) for shape in ((3,5,512), (3,5)))
        stage = SimpleNamespace(cls=torch.randn(4,3,512, generator=rng), roster_reliable=[False,True,True,True],
                                roster_inverse=[0,0,1,2], score_rows=[0,2,3], inverse=[0,1,2], image_ids=list('abc'))
        full, restricted = (make_gate(mode, heads, stage) for mode in ('full', 'visible'))
        base, part = full.prepare(stage), restricted.prepare(stage)
        _, prior = full.forward_prepared(base)
        torch.testing.assert_close(full.fused_features(base, prior), restricted.fused_features(part, prior),
                                   atol=1e-12, rtol=0)
        change = (prior.log() + torch.randn(prior.shape, generator=rng, dtype=prior.dtype) * .1).softmax(1)
        null_features = base.aligned - part.aligned
        torch.testing.assert_close(null_features @ heads[0][0].T, torch.zeros_like(null_features[..., :5]),
                                   atol=1e-10, rtol=0)
        diff = full.fused_features(base, change) - restricted.fused_features(part, change)
        weights = change[base.score_inverse].clone()
        weights[:, 2] *= base.score_reliable[:, None]
        weights /= weights.sum(1, keepdim=True)
        null_change = (weights * null_features).sum(1) - part.fixed_remainder
        torch.testing.assert_close(diff, null_change, atol=1e-12, rtol=0)
        self.assertGreater(float(diff.abs().max()), 1e-3)
        torch.testing.assert_close(full.pca_basis, restricted.pca_basis, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
