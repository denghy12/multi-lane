"""The threaded path must preserve every pixel and the worker's next RNG draw."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from multi_lane.track_a.d9_joint_data import JointEMOTIC
from multi_lane.track_a.runner import LabelView, build_transforms
from multi_lane.track_a.threaded_joint_loader import ThreadedJointLabelView


class ThreadedJointPixelsTest(unittest.TestCase):
    def test_duplicates_clipped_faces_and_stochastic_views(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            rng = np.random.default_rng(79)
            source = JointEMOTIC.__new__(JointEMOTIC)
            source.train = True
            source.classes = ('a', 'b', 'c')
            source.targets = [[0], [1, 2], [1]]
            source.face_reliable = [True, False, False]
            source.face_training_valid = [True, True, False]
            source.face_records = [{'face_crop_bbox': (10, 7, 35, 46)}] * 3
            source.body_bboxes = [(3, 2, 84, 73)] * 3
            source.person_crop_margin = 0.1
            source.file_paths = []
            for i in range(3):
                p = Path(directory) / f'{i}.jpg'
                Image.fromarray(rng.integers(0, 256, (84+i, 113, 3), dtype=np.uint8)).save(p)
                source.file_paths.append(p)
            source.transforms_by_view = {
                'full': build_transforms('clip', input_mode='full'),
                'person': build_transforms('clip', input_mode='person_crop', person_transform_mode='letterbox',
                                           person_color_jitter_probability=.7, person_color_jitter_strength=.15),
                'face': build_transforms('clip', input_mode='face_crop')}
            indices, rows = (2, 0, 1), (0, 1, 1, 0, 2, 0, 1, 2, 2)
            slow = LabelView(source, indices, (1, 2))
            fast = ThreadedJointLabelView(source, indices, (1, 2), threads=3)
            torch.manual_seed(103)
            expected = [slow[i] for i in rows]
            next_state = torch.get_rng_state()
            torch.manual_seed(103)
            actual = fast.__getitems__(rows)
            fast.pool.shutdown()
            self.assertTrue(torch.equal(next_state, torch.get_rng_state()))
            for (before, y), (after, target) in zip(expected, actual):
                self.assertTrue(torch.equal(y, target))
                self.assertEqual(before.keys(), after.keys())
                for name in before:
                    self.assertTrue(torch.equal(before[name], after[name]), name)


if __name__ == '__main__':
    unittest.main()
