import unittest

import numpy as np

from scripts.emotic.d9_gain_exposure import matched_folds


class MatchedFoldTests(unittest.TestCase):
    def test_pairs_share_fold_without_requiring_same_row_order(self):
        seen = np.array([f'seen{i}' for i in range(10)])
        unseen = np.array([f'unseen{i}' for i in range(10)])
        groups = dict(seen=dict(image_ids=seen, paired_ids=unseen),
                      unseen=dict(image_ids=unseen[::-1], paired_ids=seen[::-1]))
        folds = matched_folds(groups)
        np.testing.assert_array_equal(folds['seen'], folds['unseen'][::-1])
        np.testing.assert_array_equal(np.bincount(folds['seen']), np.full(5, 2))
        groups['unseen']['paired_ids'] = seen.copy()
        with self.assertRaises(ValueError):
            matched_folds(groups)


if __name__ == '__main__':
    unittest.main()
