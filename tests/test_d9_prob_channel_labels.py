"""Compare every official label and ordinal with the native reader, one split at a time."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import loadmat

from multi_lane.continual_datasets.continual_datasets import EMOTIC
from multi_lane.track_a.runner import task_indices
from scripts.emotic.d9_prob_channel_capture import FORMAL_COUNTS, read_label_rows
from scripts.emotic.run_r1_frozen_cross_view import input_paths


@unittest.skipUnless((input_paths().data_root / 'CVPR17_Annotations.mat').is_file(), 'requires EMOTIC annotations')
class OfficialSplitLabels(unittest.TestCase):
    def test_order_ordinals_and_five_binary_labels(self):
        inputs = input_paths()
        classes = task_indices(0)
        for split in FORMAL_COUNTS:
            with self.subTest(split=split):
                with patch('scripts.emotic.d9_prob_channel_capture.loadmat', wraps=loadmat) as mat:
                    actual = read_label_rows(split)
                self.assertEqual(mat.call_count, 1)
                self.assertEqual(mat.call_args.kwargs['variable_names'], [split])
                reference = EMOTIC(str(inputs.data_root.parent), train=split == 'train', eval_splits=(split,))
                self.assertEqual(list(actual), list(reference.sample_ids))
                np.testing.assert_array_equal(np.array([i for i, _ in actual.values()]), np.arange(len(reference)))
                expected = np.array([[c in y for c in classes] for y in reference.targets])
                np.testing.assert_array_equal(np.array([y for _, y in actual.values()]), expected)


if __name__ == '__main__':
    unittest.main()
