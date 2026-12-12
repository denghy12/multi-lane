import unittest
from types import SimpleNamespace

import numpy as np
import torch

from scripts.emotic import d9_accept_policy as policy
from scripts.emotic.d9_learn_accept_eval import diagnostics, exchange
from scripts.emotic.d9_oof_shrink_model import build
from scripts.emotic.d9_vi_strict import gates, STEP


class LearnAcceptanceTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        rng = np.random.default_rng(34)
        w = rng.normal(size=(3,512))
        weights = w[None]+.15*rng.normal(size=(3,3,512))
        self.gate = build(weights,np.zeros((3,3)),1.).eval().requires_grad_(False)
        self.gate.network[-1].weight.normal_(std=.15)
        self.gate.pca_basis.normal_(std=.05)
        self.native = (weights+.08*rng.normal(size=weights.shape),rng.normal(size=(3,3)))
        counts = np.array([2,2,1])
        self.counts = counts
        self.face = np.array([True,False,False,True,False])
        self.raw = rng.normal(size=(5,3,512))*.04
        self.q = rng.random(size=(5,3))
        self.data = policy.Batch.make(self.gate,self.raw,self.face,counts,self.q,self.native)

    def test_frozen_replay(self):
        d = self.data
        stage = SimpleNamespace(cls=torch.from_numpy(self.raw), image_ids=range(3),
                                roster_reliable=d.face,roster_inverse=d.owner,
                                inverse=d.owner,score_rows=torch.arange(5))
        pair = gates.prepare_pair(stage,self.gate,self.native,self.q,'direct_soft',STEP)
        for i,p in enumerate(pair):
            ref = self.gate.forward_prepared(p)[0]
            z = d.predict(self.gate,torch.full_like(ref,i))
            torch.testing.assert_close(z,ref,atol=1e-9,rtol=0)
        a = torch.rand((5,3),dtype=torch.double)
        other = policy.Batch.join([d,d])
        torch.testing.assert_close(other.predict(self.gate,a.repeat(2,1)),d.predict(self.gate,a).repeat(2,1))

    def test_individual_off(self):
        on,off = self.data.endpoints(self.gate)
        for i,c in np.ndindex(tuple(on.shape)):
            a = torch.ones_like(on)
            a[i,c] = 0.
            z = self.data.predict(self.gate,a)
            torch.testing.assert_close(z[i,c],off[i,c],rtol=0,atol=1e-10)
        labels = (on>off).double()
        self.assertTrue((policy.gains(on,off,labels)>=0).all())

    def test_gradient(self):
        a = torch.rand((5,3),dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x:self.data.predict(self.gate,x),(a,)))

    def test_inputs_and_supervision(self):
        rows = torch.tensor([0,2,4])
        y = torch.eye(3,dtype=torch.double)
        with self.assertRaises(ValueError):
            policy.fit(self.data,self.gate,rows,y*0,1)
        result,_,_ = policy.fit(self.data,self.gate,rows,y,2)
        self.assertTrue(all(p.grad is None for p in self.gate.parameters()))
        a = policy.infer(self.data,result)
        raw = self.raw.copy()
        raw[~self.face,2] = 900.
        other = policy.Batch.make(self.gate,raw,self.face,self.counts,self.q,self.native)
        b = policy.infer(other,result)
        for name in policy.POLICIES:
            torch.testing.assert_close(a[name],b[name])
        for scope in policy.INPUTS:
            torch.testing.assert_close(a[scope+'_hard'],(a[scope+'_soft']>=.5).double())

    def test_swap_and_auc(self):
        np.testing.assert_array_equal(exchange(self.counts,self.face),[3,2,1,0,4])
        gain = np.array([[.1],[-.5],[0.]])
        self.assertEqual(diagnostics(gain,gain)['macro_auc'],1.)
        self.assertEqual(diagnostics(gain,gain*0)['macro_auc'],.5)
