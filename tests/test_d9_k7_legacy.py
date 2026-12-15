import unittest
import numpy as np
import torch
from scripts.emotic.d9_k7_legacy import SCHEDULES, NAME, compare_cohort
from scripts.emotic.d9_k7_legacy_train import streams


class LegacyTest(unittest.TestCase):
    def test_loader_stream(self):
        self.assertEqual(SCHEDULES[NAME], (5,3,3,3,3,3,3,3))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1)
            stream = streams(torch.get_rng_state())
            self.assertEqual(len(stream),8)
            for task in stream:
                self.assertEqual(len(task),30)
                for state,seed in task:
                    self.assertTrue(torch.equal(state,torch.get_rng_state()))
                    order = torch.randperm(47,generator=torch.Generator().manual_seed(seed)).tolist()
                    loader = torch.utils.data.DataLoader(range(47),batch_size=47,shuffle=True)
                    self.assertEqual(order,next(iter(loader)).tolist())
                for _ in range(2):
                    list(torch.utils.data.DataLoader(range(1),batch_size=1,shuffle=False))

    def test_fold_and_labels(self):
        ref = dict(rows=np.array([0,1]),fold=np.array([0,1]),y=np.eye(2))
        compare_cohort(dict(ref,rows=np.array([1,0])),ref,True)
        compare_cohort(dict(ref,rows=np.array([1]),fold=np.array([-1,1])),ref,False)
        for bad in (dict(ref,fold=np.array([1,0])),dict(ref,y=np.zeros((2,2)))):
            with self.assertRaises(AssertionError):
                compare_cohort(bad,ref,True)

    def test_replay_keeps_batch_weights_and_rejects_nan(self):
        from scripts.emotic.d9_k7_legacy_train import replay_gradients, training
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.tensor(.2))
                self.b = torch.nn.Parameter(torch.tensor(.1))

            def forward(self,x,**kwargs):
                z = x['data'] * self.a + self.b
                return {'all_columns':dict(full=z,person=z*1.1,face=z*.7)}
        m = Toy()
        opt = torch.optim.Adam(m.parameters())
        x = dict(data=torch.linspace(-1,1,11*26).view(11,26),
                 face_training_valid=torch.arange(11)>7)
        y = (x['data'][:, :5] > 0).float()
        classes = list(range(5))
        _,bce,asl = training.losses(m(x),y,x['face_training_valid'],11,3,classes,protect_branches=True)
        ga, = torch.autograd.grad(bce,m.a,retain_graph=True)
        gb, = torch.autograd.grad(asl,m.b)
        a,b = replay_gradients(m,x,y,classes,[m.a],[m.b],opt)
        for v,w in [(ga,m.a.grad),(gb,m.b.grad),(a,bce),(b,asl)]:
            torch.testing.assert_close(v,w)
        x['data'][0,0] = float('nan')
        with self.assertRaises(FloatingPointError):
            replay_gradients(m,x,y,classes,[m.a],[m.b],opt)
        self.assertFalse(opt.state)

    def test_dynamic_scaling_floor(self):
        from scripts.emotic.d9_k7_legacy_train import retry_at_scale
        self.assertTrue(retry_at_scale(2.,1.))
        self.assertFalse(retry_at_scale(1.,.5))
        self.assertFalse(retry_at_scale(1.,1.))
        self.assertFalse(retry_at_scale(1.,2.))
