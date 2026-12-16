import unittest
import torch
from multi_lane.track_a.pcps import Offset


class TestOffset(unittest.TestCase):
    def test_mask_and_identity(self):
        torch.manual_seed(1)
        module = Offset()
        self.assertEqual(sum(p.numel() for p in module.parameters()), 82016)
        s = torch.randn(1,10,768).expand(3,-1,-1)
        x = torch.randn(3,2,512)
        m = torch.tensor([False,True,True])
        d = module(s,x,m)
        self.assertEqual(d.abs().sum().item(),0)
        d.sum().backward()
        self.assertGreater(module.up.weight.grad.abs().sum().item(),0)
        self.assertEqual(module.cond.weight.grad.abs().sum().item(),0)
        torch.nn.init.normal_(module.up.weight)
        base=module(s,x,m)
        x[0,1]=float('nan')
        torch.testing.assert_close(base,module(s,x,m))
        idx=torch.tensor([2,0,1])
        torch.testing.assert_close(base[idx],module(s[idx],x[idx],m[idx]))
        fixed=module(s,x,m,'constant')
        torch.testing.assert_close(fixed[0],fixed[1])
        self.assertFalse(torch.allclose(base[1],base[2]))
        self.assertFalse(torch.allclose(base[0,0],base[0,1]))
