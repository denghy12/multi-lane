from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.emotic.d9_pca_width_swap import paired_donors, read_borrowed


class GateSwapTest(unittest.TestCase):
    def test_same_reliability_pattern_and_whole_roster(self):
        stage = SimpleNamespace(
            image_ids=np.arange(5), counts=np.array([2, 2, 1, 1, 2]),
            roster_inverse=torch.tensor([0, 0, 1, 1, 2, 3, 4, 4]),
            roster_reliable=torch.tensor([True, False, True, False, True, True, False, True]))
        images, people, moved = paired_donors(stage)
        self.assertEqual(moved, 4)
        self.assertEqual(images.shape, (21, 5))
        np.testing.assert_array_equal(images[0], np.arange(5))
        for row in images[1:]:
            np.testing.assert_array_equal(row, [1, 0, 3, 2, 4])
        for row in people[1:]:
            np.testing.assert_array_equal(row, [2, 3, 0, 1, 5, 4, 6, 7])

    def test_weights_move_but_recipient_features_stay(self):
        class Gate:
            def forward_prepared(self, prepared, gate_override=None):
                weights = torch.tensor([0.2, 0.8]) if gate_override is None else gate_override
                return prepared * weights, weights

        recipients = torch.tensor([10., 20.])
        donors = np.array([[0, 1], [1, 0]])
        own, swapped = read_borrowed(Gate(), recipients, donors)
        torch.testing.assert_close(own, torch.tensor([2., 16.]))
        torch.testing.assert_close(swapped, torch.tensor([8., 4.]))


if __name__ == '__main__':
    unittest.main()
