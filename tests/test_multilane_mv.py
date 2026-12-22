import unittest
import torch
from scripts.emotic.multilane_mv import check_old, TASK_SIZES
from multi_lane.track_a.runner import compute_training_loss


class CheckMV(unittest.TestCase):
    def test_protect_old(self):
        self.assertEqual(tuple(TASK_SIZES),(5,3,3,3,3,3,3,3))
        a = {'head.bias':torch.zeros(26),'selectors':torch.zeros(8,3),
             'prompts.0':torch.zeros(2,8,4)}
        b = {k:v.clone() for k,v in a.items()}
        b['head.bias'][5] = 1
        b['prompts.0'][:,1] = 1
        check_old(a,b,1)
        with self.assertRaises(ValueError):
            check_old(a,b,2)

    def test_bce_mask(self):
        z = torch.zeros(4,26,requires_grad=True)
        use = torch.tensor([False,True,True,False])
        compute_training_loss(z[use],torch.ones(2,3),(5,6,7),1.,'legacy_full_zero').backward()
        self.assertEqual(int(z.grad.count_nonzero()),6)
        self.assertTrue((z.grad[use,5:8]<0).all())
