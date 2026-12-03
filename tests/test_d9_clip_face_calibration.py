import unittest
import numpy as np

from scripts.emotic.d9_clip_face_signal_eval import apply_calibration, fit_calibration, fold_ids


class CalibrationTest(unittest.TestCase):
    def test_folds_are_balanced_and_follow_the_original(self):
        ids = np.asarray([f'img{i}' for i in range(13)])
        folds = fold_ids(ids)
        np.testing.assert_array_equal(folds, fold_ids(ids[::-1])[::-1])
        counts = np.bincount(folds)
        self.assertEqual(len(counts),5)
        self.assertLessEqual(np.ptp(counts),1)

    def test_rare_and_reversed_classes_remain_finite(self):
        x = np.tile(np.linspace(-1.,1.,23)[:,None],(1,5))
        y = (x>0).astype(float)
        y[:,1]=0.
        y[:,2]=1.-y[:,2]
        params=fit_calibration(x,y)
        probs=apply_calibration(params,x)
        self.assertTrue(np.isfinite(probs).all())
        self.assertGreater(probs[-1,0],probs[0,0])
        self.assertAlmostEqual(params[2,2],0.)
        self.assertLess(probs[:,1].max(),.1)
