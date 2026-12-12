import unittest
import numpy as np

from scripts.emotic import d9_joint26_vi as joint
from scripts.emotic.d9_b_refine_predict import refine_features


class JointTest(unittest.TestCase):
    def test_single_head(self):
        self.assertEqual(joint.SCHEDULES['joint26'], (26,))
        self.assertEqual(len(joint.vi.CLASS_ORDER),26)

    def test_correction_handles_full_head_and_missing_faces(self):
        x = np.zeros((2,3,512))
        w = np.eye(26,512)
        q = np.ones((2,26))
        face = np.array([False,True])
        result = refine_features(x,w,np.zeros(26),q,face,'direct_soft',.003)
        np.testing.assert_array_equal(result[0,2],0)
        np.testing.assert_allclose(result[1,:,:26],.0015)
        np.testing.assert_array_equal(result[:,:,26:],0)
