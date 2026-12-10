import unittest

import numpy as np

from scripts.emotic import d9_dual_prompt_teacher as teacher
from scripts.emotic.d9_k7_dual_prompt import rank_changes


class DualPromptTests(unittest.TestCase):
    def test_evidence_and_unavailable_faces(self):
        p = np.arange(24).reshape(4,3,2).astype(float)
        table = dict(positive=p, negative=p*.5, alternate=-p)
        take = np.array([1,0,3,2])
        face = np.array([True,False,True,False])
        cols = [1,0]
        a = teacher.bank(table, take, cols, 'A')
        for arm, expected in [('B',a*.5), ('C',np.concatenate((a,a*.5),axis=-1)),
                              ('D',np.concatenate((a,-a),axis=-1))]:
            values = teacher.bank(table, take, cols, arm)
            np.testing.assert_array_equal(values, expected)
            train = np.array([True,True,False,False])
            labels = np.array([[0,1],[1,0],[0,0],[1,1]])
            model = teacher.fit_model(values, face, labels, train)
            np.testing.assert_array_equal(model['fill'], values[0,:,2::3])
            x = teacher.features(values, face, model['fill'])
            np.testing.assert_array_equal(x[1,:,2:-1:3], values[0,:,2::3])
            np.testing.assert_array_equal(x[1,:,-1], [0,0])
            self.assertTrue(np.isfinite(teacher.predict(model, values, face)).all())
            missing = teacher.fit_model(values, face & False, labels, train)
            self.assertFalse(np.any(missing['fill']))

    def test_different_originals_and_ties(self):
        counts = rank_changes(np.array([.4,.5,.5]), np.array([.6,.5,.7]),
                              np.array([1,0,0]), np.array(['a','b','a']))
        self.assertEqual((counts['pairs'],counts['corrected'],counts['worsened']), (1,1,0))
        scores = teacher.quality(np.array([.9,.5,.5,.2]),np.array([1,1,0,0]))
        self.assertEqual(scores['fp_at_recall80'], 1)
        self.assertEqual(scores['actual_recall'], 1.0)
