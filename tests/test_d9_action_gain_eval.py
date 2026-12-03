import unittest

import numpy as np

from scripts.emotic.d9_action_gain_eval import diagnostics, donor_indices, select


class ActionGainEvaluationTests(unittest.TestCase):
    def test_fixed_wins_tie_and_unavailable_faces_are_masked(self):
        scores = np.zeros((4, 17))
        scores[0, 9] = 2
        scores[1, 9] = 2
        scores[2, 1] = 1
        scores[3, 1:] = -1
        choices = select(scores, np.array([False, True, False, True]),
                         np.arange(17) >= 9)
        np.testing.assert_array_equal(choices, [0, 9, 1, 0])

    def test_donors_keep_complete_ordered_face_patterns(self):
        patterns = [(True,), (False, True), (True,), (True, False), (False, True)]
        donors = donor_indices(patterns)
        self.assertEqual(donors.shape, (20, len(patterns)))
        for d in donors:
            np.testing.assert_array_equal(np.sort(d), np.arange(len(patterns)))
            self.assertEqual([patterns[i] for i in d], patterns)
            np.testing.assert_array_equal(d == np.arange(len(patterns)), [False, False, False, True, False])

    def test_calibration_counts_all_images_and_weights_win_sizes(self):
        scores = np.zeros((4, 17))
        actions = np.array([0, 1, 1, 1])
        scores[:, 1] = [-1, 1, 2, 3]
        outcomes = scores.copy()
        outcomes[:, 1] = [0, .2, .2, -1.]
        report = diagnostics(outcomes, scores, actions, True, np.ones(4, int))
        self.assertEqual(report['selected_outcomes'], {'improved': 2, 'harmed': 1, 'tied': 0})
        self.assertAlmostEqual(report['actual_gain_mean'], -.15)
        bins = report['calibration_quartiles_low_to_high']
        self.assertEqual(sum(b['images'] for b in bins), 4)
        self.assertEqual(bins[0]['outcomes']['tied'], 1)


if __name__ == '__main__':
    unittest.main()
