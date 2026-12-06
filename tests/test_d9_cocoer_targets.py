import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from scripts.emotic import d9_cocoer_targets as guidance


class CocoERGuidanceTests(unittest.TestCase):
    def test_strict_binary_threshold(self):
        above = np.nextafter(np.float32(.3), np.float32(1.))
        targets = guidance.pseudo_labels([[.3, above, .01, 1., 0.]])
        np.testing.assert_array_equal(targets, [[0, 1, 0, 1, 0]])

    def test_heldout_teacher_uses_trained_face_imputation_without_labels(self):
        model = dict(center=[0.]*4, scale=[1.]*4, weight=[0., 0., 1., .2], bias=0.)
        fitted = dict(models=[model]*5, face_fill=[.17]*5)
        cos = np.zeros((2, 5, 3))
        cos[:, :, 2] = .25
        face = np.array([False, True])
        with patch.object(guidance, '_cosines', return_value=(cos, face)):
            p = guidance.apply_teacher(fitted, '.', 'test', ['a', 'b'], face)
        np.testing.assert_allclose(p, np.broadcast_to(expit([[.17], [.45]]), (2, 5)))
        with self.assertRaises(ValueError):
            guidance.apply_teacher(fitted, '.', 'train', ['a', 'b'], face)
