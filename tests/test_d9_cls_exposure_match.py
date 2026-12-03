from dataclasses import replace
import unittest

import numpy as np
import torch

from scripts.emotic.d9_cls_anchored_gate_eval import Stage
from scripts.emotic.d9_cls_exposure_match import match_roles


def stage_fixture(extra_scored=False):
    counts = np.array([2, 1, 2, 2, 1], dtype=np.int64)
    roster_inverse = torch.from_numpy(np.repeat(np.arange(len(counts)), counts))
    reliable = torch.tensor([True, False, False, True, False, True, False, False])
    score_rows = torch.tensor([7, 5, 0, 3, 2, 6] if extra_scored else [7, 5, 0, 3, 2])
    label_codes = torch.tensor([9, 17, 17, 3, 9, 4] if extra_scored else [9, 17, 17, 3, 9])
    labels = ((label_codes[:, None] >> torch.arange(5)) & 1).float()
    roster_ids = np.array([f'person-{index}' for index in range(len(roster_inverse))])
    return Stage(torch.arange(len(roster_ids), dtype=torch.float32).view(-1, 1, 1).expand(-1, 3, 512),
                 reliable, roster_inverse, score_rows, labels, reliable[score_rows], roster_inverse[score_rows],
                 torch.zeros(len(score_rows), 5, 3), np.array(['a', 'b', 'c', 'd', 'e']),
                 roster_ids[score_rows.numpy()], roster_ids, counts, {'split': 'train', 'smoke': False})


class ExposureMatchingTest(unittest.TestCase):
    def test_exact_pairing_and_complete_roster_remap(self):
        stage = stage_fixture()
        # The image and scored-person counts coincide but their orders differ.
        exposure = np.array([True, False, True, True, False])
        groups, report = match_roles(stage, exposure)
        self.assertEqual(groups['unseen'].image_ids.tolist(), ['b', 'd'])
        self.assertEqual(groups['seen'].image_ids.tolist(), ['a', 'e'])
        self.assertEqual(report['balance']['exact_all_pairs'], 2)
        self.assertEqual([(p['unseen_image_id'], p['seen_image_id']) for p in report['pairs']],
                         [('b', 'e'), ('d', 'a')])
        self.assertEqual(groups['unseen'].roster_ids.tolist(), ['person-2', 'person-5', 'person-6'])
        self.assertEqual(groups['unseen'].sample_ids.tolist(), ['person-5', 'person-2'])
        for group in groups.values():
            torch.testing.assert_close(group.roster_inverse[group.score_rows], group.inverse)
            torch.testing.assert_close(group.roster_reliable[group.score_rows], group.reliable)
            self.assertEqual(group.roster_ids[group.score_rows.numpy()].tolist(), group.sample_ids.tolist())

    def test_original_order_vector_and_inconsistent_scoring_roles(self):
        stage = stage_fixture(extra_scored=True)
        groups, _ = match_roles(stage, np.array([True, False, True, False, True]))
        self.assertEqual(groups['unseen'].image_ids.tolist(), ['b', 'd'])
        with self.assertRaisesRegex(ValueError, 'same exposure role'):
            match_roles(stage, np.array([True, False, True, True, False, True]))

    def test_only_smoke_may_drop_unseen_originals(self):
        stage = stage_fixture()
        exposure = np.array([False, False, True, False, False])
        with self.assertRaisesRegex(ValueError, 'TRAIN metadata'):
            match_roles(replace(stage, identity={'split': 'val'}), exposure)
        with self.assertRaisesRegex(ValueError, 'formal matching'):
            match_roles(stage, exposure)
        smoke = replace(stage, identity={'split': 'train', 'smoke': True})
        groups, report = match_roles(smoke, exposure)
        self.assertEqual(groups['seen'].image_ids.tolist(), ['a'])
        self.assertEqual(groups['unseen'].image_ids.tolist(), ['d'])
        self.assertEqual(report['pools']['discarded_unseen_images'], 3)


if __name__ == '__main__':
    unittest.main()
