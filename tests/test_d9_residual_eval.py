import unittest

import numpy as np

from scripts.emotic.d9_residual_eval import _ranking_changes, evaluate


class TestResidualEvaluation(unittest.TestCase):
    def test_rank_crossings_and_ties(self):
        labels = np.array([1, 0, 0, 0, 0, 0])
        old = np.array([.5, .7, .3, .5, .6, .5])
        new = np.array([.5, .3, .7, .9, .5, .5])
        result = _ranking_changes(old, new, labels)
        self.assertEqual(result, dict(pairs=5, corrected=1, broken=1, wrong_to_tie=1,
                                      tie_to_right=0, right_to_tie=0, tie_to_wrong=1, unchanged=1,
                                      tied_before=2, tied_after=2))

    def test_identical_predictions_and_original_weighted_bce(self):
        y = np.zeros((4, 5))
        y[0] = 1
        z = np.zeros_like(y)
        z[0] = -2.
        b = dict(labels=y, image_ids=np.arange(2), sample_ids=np.array([0, 1, 3, 4]),
                 inverse=np.array([0, 1, 1, 1]), score_rows=np.array([0, 1, 3, 4]),
                 roster_ids=np.arange(5), roster_inverse=np.array([0, 1, 1, 1, 1]))
        p = {key: z for key in ('baseline', 'hard', 'soft')}
        out = evaluate(b, p, draws=5)
        expected = (np.logaddexp(0., 2.) + np.log(2.)) / 2.
        self.assertAlmostEqual(out['methods']['baseline']['image_bce'], expected)
        for comparison in out['comparisons'].values():
            self.assertEqual(comparison['metrics']['mAP'], dict(delta=0., ci95=[0., 0.]))
            self.assertEqual(comparison['per_class']['Anger']['ranking']['corrected'], 0)
            self.assertEqual(comparison['per_class']['Anger']['ranking']['unchanged'], 3)
            self.assertEqual(comparison['per_class']['Anger']['probability_mean_abs_change_pp'], 0.)


if __name__ == '__main__':
    unittest.main()
