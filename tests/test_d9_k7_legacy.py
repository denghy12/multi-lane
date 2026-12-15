import unittest
import numpy as np
import torch
from scripts.emotic.d9_k7_legacy import SCHEDULES, NAME, compare_cohort
from scripts.emotic.d9_k7_legacy_train import streams


class LegacyTest(unittest.TestCase):
    def test_loader_stream(self):
        self.assertEqual(SCHEDULES[NAME], (5,3,3,3,3,3,3,3))
        gen = torch.Generator().manual_seed(1)
        stream = streams(gen.get_state())
        self.assertEqual(len(stream),8)
        for task in stream:
            self.assertEqual(len(task),30)
            for state, seed in task:
                g = torch.Generator().set_state(state)
                self.assertEqual(torch.empty((),dtype=torch.int64).random_(generator=g).item(),
                                 torch.empty((),dtype=torch.int64).random_(generator=gen).item())
                order = torch.randperm(47,generator=torch.Generator().manual_seed(seed)).tolist()
                self.assertEqual(order,list(torch.utils.data.RandomSampler(range(47),generator=gen)))
            for _ in range(2):
                torch.empty((),dtype=torch.int64).random_(generator=gen)

    def test_fold_and_labels(self):
        ref = dict(rows=np.array([0,1]),fold=np.array([0,1]),y=np.eye(2))
        compare_cohort(dict(ref,rows=np.array([1,0])),ref,True)
        compare_cohort(dict(ref,rows=np.array([1]),fold=np.array([-1,1])),ref,False)
        for bad in (dict(ref,fold=np.array([1,0])),dict(ref,y=np.zeros((2,2)))):
            with self.assertRaises(AssertionError):
                compare_cohort(bad,ref,True)
