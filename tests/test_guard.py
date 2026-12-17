import unittest

import torch
from multi_lane.track_a.pcps_guard import GuardBank, ARMS, conditions, bounded


class GuardTest(unittest.TestCase):
    def test_original_and_caps(self):
        torch.manual_seed(1)
        b=GuardBank(0)
        q=torch.randn(3,10,768)
        x=torch.randn(3,16,768)
        c=torch.randn(3,2,512)
        m=torch.tensor([True,False,True])
        u=conditions(c,m)
        c[1,1]=float('nan')
        torch.testing.assert_close(u,conditions(c,m))
        s,r,v=b(q,x,u)
        self.assertEqual(len(s),len(ARMS)+1)
        torch.testing.assert_close(s,s[-1:].expand_as(s))
        for p in b.paths:
            torch.nn.init.normal_(p.up.weight,std=20)
        s,r,v=b(q,x,u)
        for i,a in enumerate((.01,.05,.10)):
            self.assertLess(float(r[i+1].max()),a+1e-6)
            self.assertLess(float(v[i+4].max()),a+1e-6)
        s[0].sum().backward()
        self.assertGreater(float(b.paths[0].up.weight.grad.abs().max()),0)
        for p in list(b.paths)[1:]:
            self.assertEqual(float(p.up.weight.grad.abs().max()),0)
        z=bounded(torch.zeros_like(q),q,.1)
        self.assertEqual(float(z.abs().max()),0)
