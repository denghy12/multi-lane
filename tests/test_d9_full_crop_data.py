import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from multi_lane.track_a.d9_full_crop_data import FullCropTrainingSource, full_training_crop
from multi_lane.track_a.d9_joint_data import JointEMOTIC
from multi_lane.track_a.runner import build_transforms


class FullTrainingCropTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.random.default_rng(6).integers(
            0, 256, size=(96, 128, 3), dtype=np.uint8))
        self.transforms = build_transforms('clip', (.05, 1.))

    def test_historical_replays_entire_joint_worker_stream(self):
        # Consecutive examples also catch missing Person/Face draws after a Full crop.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'original.png'
            self.image.save(path)
            original = object.__new__(JointEMOTIC)
            original.file_paths = [path, path]
            original.body_bboxes = [[0, 0, 8, 16], [92, 40, 110, 60]]
            original.face_records = [{}, {}]
            original.face_training_valid = original.face_reliable = [False, False]
            original.sample_ids = ['img/0', 'img/1']
            original.classes = ['a', 'b']
            original.targets = [[0], [1]]
            original.person_crop_margin = .15
            original.train = True
            original.transforms_by_view = {
                'full': self.transforms,
                'person': build_transforms('clip', (.05, 1.), 'person_crop', 'letterbox', .1, .2),
                'face': build_transforms('clip', (.05, 1.), 'face_crop'),
            }
            full_only = object.__new__(FullCropTrainingSource)
            full_only.__dict__.update(original.__dict__, mode='historical', seed=1)
            full_only.set_epoch(0, 1)
            torch.manual_seed(68)
            expected = [original[i] for i in (0, 1)]
            expected_rng = torch.get_rng_state()
            torch.manual_seed(68)
            for i, (data, target) in enumerate(expected):
                actual, actual_target = full_only[i]
                self.assertTrue(torch.equal(actual['full'], data['full']))
                self.assertTrue(torch.equal(actual_target, target))
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))

    def test_exact_miss_retries_once_and_preserves_the_next_rng_draw(self):
        train = self.transforms[0]
        cropper = train.transforms[0]
        first = (0, 0, 24, 24)
        visible = (0, 20, 24, 24)
        target = (24, 0, 32, 8)  # touching edges have zero area

        def draws(second):
            crops = iter([first, second])

            def draw(*args):
                torch.rand(3)
                return next(crops)
            return draw

        def run(box, mode, second):
            with patch.object(cropper, 'get_params', side_effect=draws(second)) as draw:
                torch.manual_seed(7)
                pixels, counts = full_training_crop(self.image, box, train, mode, 1, 0, 1, 'img/0')
                return pixels, counts.tolist(), draw.call_count, torch.get_rng_state()

        original, _, _, expected_rng = run(target, 'historical', visible)
        rescued, counts, calls, rng = run(target, 'miss_retry', visible)
        self.assertFalse(torch.equal(rescued, original))
        self.assertTrue(torch.equal(rng, expected_rng))
        self.assertEqual((counts, calls), ([1, 1, 1, 1, 1, 0, 0], 2))
        _, counts, calls, _ = run(target, 'miss_retry', first)
        self.assertEqual((counts, calls), ([1, 1, 1, 1, 0, 0, 1], 2))
        for box, valid in [((23, 0, 32, 8), 1), ((-8, -8, -2, -2), 0)]:
            pixels, counts, calls, _ = run(box, 'miss_retry', visible)
            self.assertTrue(torch.equal(pixels, original))
            self.assertEqual((counts, calls), ([valid, 0, 0, 0, 0, 0, 0], 1))

    def test_random_control_selection_is_independent_of_target_geometry(self):
        cropper = self.transforms[0].transforms[0]
        for selected in (False, True):
            selections = []
            for box in [None, (100, 80, 108, 88), (0, 0, 6, 8)]:
                # Force the independent hash to the low or high end for repeatable coverage.
                with patch('multi_lane.track_a.d9_full_crop_data._draw_key',
                           return_value=0 if selected else 2**64 - 1), \
                     patch.object(cropper, 'get_params', side_effect=[(0, 0, 24, 24), (72, 92, 24, 24)]):
                    _, counts = full_training_crop(
                        self.image, box, self.transforms[0], 'random_retry', 1, 2, 3, 'img/1')
                selections.append(counts.tolist())
            self.assertEqual([row[2] for row in selections], [int(selected)] * 3)
            self.assertEqual(selections[1][4], int(selected))  # previously missed, now rescued
            self.assertEqual(selections[2][5], int(selected))  # newly lost in the second crop


if __name__ == '__main__':
    unittest.main()
