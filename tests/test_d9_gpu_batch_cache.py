import random
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from multi_lane.track_a.online_batch_cache import EpochLane, unchanged


class RandomRows(Dataset):
    def __len__(self):
        return 9

    def __getitem__(self, index):
        return torch.tensor([index,random.random(),float(np.random.rand()),float(torch.rand(()))],dtype=torch.float64)


class EpochTest(unittest.TestCase):
    def test_both_worker_streams_in_odd_batch_epochs(self):
        source=RandomRows()
        epochs=(4,8)
        lane=EpochLane(source,epochs,10001,4,4)
        produced={int(i):batch for i,batch in DataLoader(lane,batch_size=None,num_workers=2,
                                                          collate_fn=unchanged) if i>=0}
        self.assertEqual(len(produced),6)
        for epoch in epochs:
            g=torch.Generator().manual_seed(10001+epoch)
            native=DataLoader(source,batch_size=4,shuffle=True,num_workers=2,generator=g)
            for j,expected in enumerate(native):
                torch.testing.assert_close(produced[(epoch-4)*3+j],expected,rtol=0,atol=0)
