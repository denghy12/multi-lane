import unittest
import numpy as np
import torch
from scripts.emotic.d9_vi_strict import adjust, check_rows, split_indices
from scripts.emotic.d9_vi_repair_teacher import classification_loss
from scripts.emotic.d9_b_refine_predict import refine_features


class StrictTests(unittest.TestCase):
    def test_unscored_roster_person(self):
        from scripts.emotic.d9_vi_strict_eval import roster_counts
        rows = np.array([1,-1,0])
        counts = roster_counts(['a','a','b'])
        np.testing.assert_array_equal(counts[rows >= 0],[2,1])

    def test_negative_gradient(self):
        z = torch.zeros(2, requires_grad=True)
        classification_loss(z,torch.tensor([0.,1.]),1.5).backward()
        torch.testing.assert_close(z.grad,torch.tensor([.375,-.25]))

    def test_outer_and_inner(self):
        slot = np.repeat(np.arange(7),3)
        rows = np.flatnonzero(np.arange(21)%3!=2)
        for f in range(7):
            train,fit,valid = split_indices(rows,slot,f)
            self.assertFalse((slot[train]==f).any())
            np.testing.assert_array_equal(np.sort(np.r_[fit,valid]),train)
            self.assertFalse(set(slot[fit]) & set(slot[valid]))

    def test_extra_person_rejected(self):
        people = np.array(['train:a#person=0','train:a#person=1'])
        meta = dict(folds=[dict(holdout_images=['train:a'],fold=0,
                                task_holdouts={'0':{'holdout_score_ids':people[:1]}})],
                    tasks={'0':{'all_score_ids':people[:1]}})
        labels = np.array([[1,0],[0,0]])
        check_rows(people,np.array([0]),labels,[0,0],meta,0)
        with self.assertRaises((AssertionError,ValueError)):
            check_rows(people,np.array([0,1]),labels,[0,0],meta,0)
        with self.assertRaises(AssertionError):
            check_rows(people,np.array([0]),labels,[0,1],meta,0)

    def test_reliability_and_fallback(self):
        y = np.array([[1,1,1],[0,0,0],[1,1,0],[0,0,0]])
        z = (2*y-1)*np.array([7,-7,1])
        a = adjust(z,y,1.)
        self.assertEqual(a['fallback'],[2])
        self.assertGreater(a['trust'][0],.99)
        self.assertLess(a['trust'][1],.01)
        self.assertEqual(a['trust'][2],1.)
        self.assertTrue(np.all(np.abs(a['bias'])<=2))

    def test_feature_gain(self):
        h = np.zeros((1,3,2))
        moved = refine_features(h,np.eye(2),np.zeros(2),np.ones((1,2)),np.array([False]),
                                'direct_soft',.003,[0.,.5])
        np.testing.assert_allclose(moved, [[[0.,.00075],[0.,.00075],[0.,0.]]])
