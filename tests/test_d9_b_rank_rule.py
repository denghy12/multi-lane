import unittest

import numpy as np

from scripts.emotic.d9_b_rank_rule import counts_for_fold, task_evidence


class PairTest(unittest.TestCase):
    def test_bruteforce_including_ties_and_same_image(self):
        rng = np.random.default_rng(39)
        y, z, q, owners = (rng.integers(2, size=221), rng.integers(4, size=221),
                            rng.integers(5, size=221), rng.integers(12, size=221))
        actual = counts_for_fold(z, q, y, owners)
        pairs = [(i, j) for i in np.flatnonzero(y) for j in np.flatnonzero(y == 0) if owners[i] != owners[j]]
        self.assertEqual(actual['eligible_pairs'], len(pairs))
        self.assertEqual(actual['corrected'], sum(z[i] < z[j] and q[i] > q[j] for i, j in pairs))
        self.assertEqual(actual['harmed'], sum(z[i] > z[j] and q[i] < q[j] for i, j in pairs))
        self.assertEqual(actual['tie_pairs'], sum(z[i] == z[j] or q[i] == q[j] for i, j in pairs))

    def test_fold_boundaries_and_empty(self):
        data = dict(images=np.arange(6), folds=np.array([0, 0, 0, 1, 1, 1]),
                    targets=np.array([[1, 0], [0, 0], [0, 0]]*2),
                    logits=np.array([[1, 1], [2, 1], [3, 1], [8, 1], [7, 1], [6, 1]]),
                    teacher=np.array([[.2,.5], [.1,.5], [.3,.5], [.5,.5], [.6,.5], [.4,.5]]))
        a,b = task_evidence(data, ['x','y'])
        self.assertEqual((a['corrected'], a['harmed'], a['gain']), (1,1,.5))
        self.assertEqual((b['corrected'], b['harmed'], b['gain']), (0,0,0.))
        data['images'][3] = 0
        with self.assertRaisesRegex(ValueError, 'different folds'):
            task_evidence(data, ['x','y'])
