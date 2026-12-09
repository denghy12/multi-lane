import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from multi_lane.track_a.d9_shift_rank_data import Task7ShiftPairs, direction_order, normalize_views
from multi_lane.track_a.d9_validation_perturbations import VIEW_NAMES, build_validation_views
from multi_lane.track_a.runner import build_transforms


class Task7ShiftDataTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'people.png'
        y, x = np.indices((256, 256))
        self.image = Image.fromarray(np.stack((x, y, (x + y) % 251), -1).astype(np.uint8))
        self.image.save(self.path)
        self.source = SimpleNamespace(
            train=True, splits=['train'], input_mode='full', file_paths=[self.path] * 6,
            sample_ids=[f'train:people.png#person={i}' for i in range(6)],
            targets=[[0], [0, 23, 25], [24], [23], [25], [23]],
            body_bboxes=[None, (100, 100, 120, 120), (17, 17, 220, 239),
                         (17, 17, 239, 239), (10, 40, 100, 150), None])

    def test_reference_pixels_and_shared_epoch_preference(self):
        self.source.body_bboxes[2] = (60, 60, 220, 210)
        rows = Task7ShiftPairs(self.source, seed=17, indices=[1, 2])
        archive, _ = build_validation_views(self.image, None, uint8=True)
        _, reference = build_transforms('clip', input_mode='full')
        for epoch in range(4):
            rows.set_epoch(epoch)
            a, b = rows[0], rows[1]
            self.assertEqual(a['direction'], b['direction'])
            self.assertEqual(a['direction'], rows.preferred_direction)
            self.assertEqual(a['views'].dtype, torch.uint8)
            self.assertEqual(tuple(a['views'].shape), (2, 3, 224, 224))
            self.assertTrue(torch.equal(normalize_views(a['views'][0]), reference(self.image)))
            idx = VIEW_NAMES.index(a['direction'])
            self.assertTrue(torch.equal(a['views'][1], archive[idx]))
            self.assertTrue(a['eligible'])

    def test_roster_labels_target_box_fallback_and_identity(self):
        rows = Task7ShiftPairs(self.source)
        self.assertEqual(rows.indices, (1, 2, 3, 4, 5))
        use_right = next(i for i in range(4) if direction_order(1, i)[0] == 'right')
        rows.set_epoch(use_right)
        a, b = rows[0], rows[1]
        self.assertEqual(a['target'].tolist(), [1., 0., 1.])
        self.assertEqual(b['image_id'], a['image_id'])
        self.assertNotEqual(b['sample_id'], a['sample_id'])
        self.assertEqual(a['direction'], 'right')
        self.assertEqual(b['direction'], 'left')  # only safe window
        self.assertTrue(b['eligible'])
        for idx in (2, 3, 4):  # center only; center unsafe despite safe left; invalid box
            item = rows[idx]
            self.assertFalse(item['eligible'])
            self.assertEqual(item['direction'], 'center')
            self.assertTrue(torch.equal(*item['views'].unbind(0)))
        with self.assertRaises(ValueError):
            Task7ShiftPairs(self.source, indices=[0])

    def test_direction_schedule_is_balanced_and_reproducible(self):
        for start in (0, 4, 8):
            orders = [direction_order(77, epoch) for epoch in range(start, start + 4)]
            self.assertEqual({x[0] for x in orders}, {'left', 'right', 'up', 'down'})
            for epoch, order in enumerate(orders, start):
                self.assertEqual(order, direction_order(77, epoch))
                self.assertEqual(len(set(order)), 4)
