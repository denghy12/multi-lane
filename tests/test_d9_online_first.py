import unittest
from unittest.mock import Mock
import torch
from multi_lane.track_a.online_first import OnlineRule
from multi_lane.track_a.summary_logit_fusion import fused_logits, masked_weights
from scripts.emotic.d9_online_visits import Visits


class OnlineFirstTest(unittest.TestCase):
    def test_running_moments_use_only_current_and_previous_batches(self):
        gate=OnlineRule(True)
        x=torch.arange(40).reshape(5,8).float()
        gate.observe_features(x[:2])
        torch.testing.assert_close(gate.center,x[:2].mean(0))
        gate.observe_features(x[2:])
        torch.testing.assert_close(gate.center,x.mean(0))
        torch.testing.assert_close(gate.ss/gate.count,x.var(0,unbiased=False))

    def test_only_gate_receives_fusion_gradient(self):
        gate=OnlineRule(True)
        x=torch.arange(24).reshape(3,8).float()
        gate.observe_features(x)
        s,_=gate(x)
        torch.testing.assert_close(s,torch.tensor([[1.,0,0]]).expand(3,-1))
        z=torch.randn(3,4,3,requires_grad=True)
        flag=torch.tensor([True,False,True])
        fused_logits(z,s,torch.arange(3),flag).sum().backward()
        self.assertIsNone(z.grad)
        self.assertGreater(gate.matrix.grad.abs().sum().item(),0.)
        self.assertEqual(masked_weights(s,flag)[1,2].item(),0.)

    def test_order_mismatch_detected_at_epoch_end(self):
        v=Visits.__new__(Visits)
        v.seen={'first'}
        v.lookup={'first':0,'second':1}
        v.buffer={}
        with self.assertRaisesRegex(ValueError,'eligible original'):
            v.report(2)
