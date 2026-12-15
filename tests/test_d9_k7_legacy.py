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
