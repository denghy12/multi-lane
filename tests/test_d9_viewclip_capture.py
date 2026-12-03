import unittest

import numpy as np
import torch

from scripts.emotic.d9_viewclip_capture import merge_masks, score_batch


class ViewClipCaptureTest(unittest.TestCase):
    def test_person_ids_across_tasks_must_keep_the_same_mask(self):
        roster = {}
        merge_masks(roster, np.array(['a', 'b']), np.array([True, False]))
        merge_masks(roster, np.array(['b', 'c']), np.array([False, True]))
        self.assertEqual(roster, {'a': True, 'b': False, 'c': True})
        with self.assertRaises(ValueError):
            merge_masks(roster, np.array(['b']), np.array([True]))

    def test_same_original_shared_but_each_reliable_crop_scored_separately(self):
        groups = [
            ('first', torch.tensor([1.]), torch.tensor([[2.], [3.]]),
             torch.tensor([[4.], [999.]]), torch.tensor([True, False])),
            ('second', torch.tensor([5.]), torch.tensor([[6.]]), torch.tensor([[7.]]), torch.tensor([True])),
        ]
        captured = []

        def encode(pixels):
            captured.append(pixels[:, 0].tolist())
            return torch.cat([pixels, -pixels], dim=1)

        images, scores = score_batch(groups, encode, 2)
        self.assertEqual(images, ('first', 'second'))
        self.assertEqual(captured, [[1., 5.], [2., 3., 6.], [4., 7.]])
        torch.testing.assert_close(scores[:, :, 0], torch.tensor([[1., 2., 4.], [1., 3., 0.], [5., 6., 7.]]))
        torch.testing.assert_close(scores[:, :, 1], -scores[:, :, 0])


if __name__ == '__main__':
    unittest.main()
