import unittest
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.runner import average_precision
from scripts.emotic.d9_accept_search import FrozenHead, ap_options, binary, optimistic_ap, search
from scripts.emotic.d9_oof_shrink_model import build


class AcceptanceTest(unittest.TestCase):
    def test_ap_update(self):
        rng = np.random.default_rng(77)
        for n in (1,2,5):
            z = rng.normal(size=(51,3))
            y = rng.integers(2,size=(51,3)).astype(float)
            pool = rng.normal(size=(32,n,3))
            labels = y[-n:]
            delta = ap_options(z[:-n],y[:-n],pool,labels,y.sum(0))
            absolute = np.array([sum(average_precision(a,b) for a,b in zip(
                np.concatenate((z[:-n],scores)).T, y.T)) for scores in pool])
            np.testing.assert_allclose(delta-delta[0],absolute-absolute[0],rtol=0,atol=1e-12)

    def test_bound_favors_positives_in_tie(self):
        z = np.zeros((2,1))
        self.assertAlmostEqual(optimistic_ap(z,z,np.array([[0.],[1.]]))[0],100.,places=4)

    def model(self):
        torch.manual_seed(12)
        rng = np.random.default_rng(34)
        w = rng.normal(size=(3,512))
        weights = w[None]+.15*rng.normal(size=(3,3,512))
        gate = build(weights,np.zeros((3,3)),1.).eval()
        gate.network[-1].weight.normal_(std=.15)
        gate.pca_basis.normal_(std=.05)
        counts = np.array([2,4])
        owner = torch.arange(2).repeat_interleave(torch.tensor(counts))
        stage = SimpleNamespace(cls=rng.normal(size=(6,3,512))*.04, counts=counts,
                                roster_reliable=np.array([True,False,False,True,True,False]),
                                image_ids=['a','b'],score_rows=torch.arange(6),
                                roster_inverse=owner,inverse=owner)
        return FrozenHead(stage,gate,rng.uniform(size=(6,3)))

    @torch.inference_mode()
    def test_bounds_and_replay(self):
        h = self.model()
        a = binary(6).reshape(-1,2,3)
        z = h.options(0,a)
        lo,hi = h.bounds(0)
        self.assertTrue((lo<=z).all() and (hi>=z).all())
        for index in (0,1,11,24,63):
            masks = np.vstack((a[index],np.ones((4,3))))
            np.testing.assert_allclose(h.replay(masks)[:2],z[index],atol=1e-10,rtol=0)
        self.assertTrue((h.delta[~h.face,:,2]==0).all())

    @torch.inference_mode()
    def test_search_and_unscored(self):
        h = self.model()
        y = np.eye(3)[[0,1,2,0,1,2]]
        result,audit = search(h,y,np.array([1,-1,3,2,0,4]),sweeps=1)
        self.assertTrue(result['search_mask'][1].all())
        self.assertEqual(audit['large_images'],1)
        self.assertEqual(audit['joint_images'],1)
        np.testing.assert_allclose(h.replay(result['search_mask']),result['search'],rtol=0,atol=1e-9)
