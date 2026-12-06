import unittest

import numpy as np

from scripts.emotic.d9_oracle_metrics import evaluate_actions


class TestOracleMetrics(unittest.TestCase):
    def test_person_tradeoff_and_roster_matching(self):
        # Two opposing people in the same photo. An unscored person in 'solo_scored'
        # is present in the full roster but cannot contribute to the supervision.
        logits = np.array([[0, 3, -1], [0, 1, -3], [0, -2, 2], [0, -2, 1.5],
                           [0, 0, 0]])[:, :, None]
        labels = np.array([1, 0, 0, 1, 0])[:, None]
        ids = ['multi', 'multi', 'solo', 'solo_scored', 'other']
        patterns = {'multi': (True, True), 'solo': (False,), 'solo_scored': (True, True),
                    'other': (False,)}
        summary, arrays = evaluate_actions(logits, labels, ids, np.array([1, 1, 0, 1, 0], bool),
                                          complete_patterns=patterns, global_action=0, n_bootstrap=8)
        self.assertEqual(summary['groups']['roster_multi']['images'], 2)
        self.assertEqual(summary['groups']['scored_multi']['images'], 1)
        self.assertGreater(summary['groups']['scored_multi']['sharing_cost'], 0)
        self.assertEqual(summary['groups']['scored_single']['sharing_cost'], 0)
        self.assertEqual(summary['mixed_example']['image_id'], 'multi')
        self.assertEqual(summary['swap']['movable_images'], 4)
        self.assertEqual(summary['methods']['fixed'], summary['methods']['train_global'])
        for assignment in arrays['swap_donors']:
            for i, donor in enumerate(assignment):
                self.assertNotEqual(i, donor)
                self.assertEqual(patterns[arrays['image_ids'][i]], patterns[arrays['image_ids'][donor]])

    def test_global_selection_gives_equal_weight_to_originals(self):
        # All four members of the first group weakly favor action 1, while both
        # single-person groups favor keeping the fixed action. A person mean would choose 1.
        logits = np.array([[0, 1]] * 4 + [[0, -.5]] * 2)[:, :, None]
        summary, arrays = evaluate_actions(logits, np.ones((6, 1)), list('aaaabc'), np.ones(6, bool),
                                          n_swaps=1, n_bootstrap=2)
        self.assertEqual(summary['global_action'], 0)
        self.assertEqual(arrays['person_loss'].mean(0).argmin(), 1)
        self.assertEqual(summary['groups']['all']['sharing_cost'], 0)
        self.assertIsNone(summary['mixed_example'])

    def test_ties_and_subset_validation(self):
        logits = np.full((1, 3, 1), 20.)
        labels = np.ones((1, 1))
        summary, arrays = evaluate_actions(logits, labels, ['only'], np.array([True]),
                                          n_swaps=1, n_bootstrap=2)
        self.assertIsNone(summary['groups']['all']['retained_fraction'])
        self.assertEqual(summary['groups']['all']['image_oracle_change']['tied'], 1)
        self.assertEqual(arrays['person_action'].item(), 0)
        with self.assertRaises(ValueError):
            evaluate_actions(logits, labels, ['only'], np.array([True]), complete_patterns={'only': (False,)})


if __name__ == '__main__':
    unittest.main()
