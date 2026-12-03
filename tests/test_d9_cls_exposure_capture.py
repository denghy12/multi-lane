import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.emotic import d9_cls_exposure_capture as capture


class ExposureCaptureTest(unittest.TestCase):
    def setUp(self):
        self.images = np.array(['train:set/a.jpg', 'train:set/b.jpg'])
        self.sample_ids = np.array([self.images[1] + '#person=0', self.images[0] + '#person=0'])
        self.scored = dict(sample_ids=self.sample_ids, targets=np.zeros((2, 5), dtype=np.float32),
                           reliable=np.array([True, False]), branch_logits=np.zeros((2, 5, 3), dtype=np.float32),
                           exposure=np.array([True, False]))

    def test_read_stage_keeps_unscored_people_and_exact_score_order(self):
        roster = np.array([self.images[0] + '#person=0', self.images[0] + '#person=1', self.images[1] + '#person=0'])
        cls = np.zeros((3, 3, 512), dtype=np.float32)
        cls[:, :, 0] = 1.
        origin = dict(source='equal90', split='train')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'train.npz'
            capture.save_npz(path, image_ids=self.images, counts=np.array([2, 1]), roster_ids=roster,
                             roster_reliable=np.array([False, True, True]), cls=cls, **self.scored)
            capture.write_json(path.with_suffix('.json'), dict(identity=capture.capture_identity(origin, True),
                               sha256=capture.sha256_file(path), cls_width=512, view_order=list(capture.VIEWS),
                               images=2, roster_people=3, scored_people=2))
            with patch.object(capture, 'read_scored', return_value=(self.scored, origin)):
                stage = capture.read_stage(Path(temporary), 'train', True)
        np.testing.assert_array_equal(stage.roster_ids, roster)
        self.assertEqual(stage.score_rows.tolist(), [2, 0])
        self.assertEqual(stage.roster_inverse.tolist(), [0, 0, 1])
        self.assertEqual(stage.inverse.tolist(), [1, 0])

    def test_reject_role_disagreement_within_one_original(self):
        with self.assertRaisesRegex(ValueError, 'role differs'):
            capture.check_train_counts(self.images[[0, 0, 1]], np.array([False, True, True]), True)

    def test_test_refuses_to_read_sources_without_current_seal(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(capture, 'read_scored') as read:
            with self.assertRaisesRegex(ValueError, 'Validation seal'):
                capture.read_stage(Path(temporary), 'test', True)
        read.assert_not_called()


if __name__ == '__main__':
    unittest.main()
