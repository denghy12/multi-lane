import unittest

import numpy as np

from scripts.emotic.d9_viewclip_eight_run import budget_row, diagnostics


class ReliabilityEvaluationTest(unittest.TestCase):
    def test_top_budget_and_images_have_equal_weight(self):
        # Three selected people lie in two originals; people from a crowded original
        # must not dominate the other selected image.
        people = 11
        y = np.arange(people) % 2
        owners = np.array([0, 0, 1, 2, 2, 2, 2, 2, 3, 3, 3])
        gains = np.array([0.1, 0.3, -0.4] + [0.0] * 8)
        scores = np.arange(people, 0, -1)
        row = budget_row(scores, gains, y, owners, np.ones(people, bool))
        self.assertEqual((row['selected_people'], row['selected_images']), (3, 2))
        self.assertEqual((row['selected_unmarked'], row['helped'], row['harmed']), (2, 2, 1))
        self.assertAlmostEqual(row['image_mean_actual_gain'], -0.1)

    def test_face_disagreement_excludes_missing_faces_and_uses_no_outcome_in_selection(self):
        logits = np.array([[[-1., -2., 0.]], [[-2., -3., 3.]], [[0., -1., 3.]]])
        arrays = dict(branches=logits, labels=np.zeros((3, 1)), reliable=np.array([True, False, True]),
                      inverse=np.arange(3), actual_gain=np.zeros((3, 1, 3)),
                      score_only_gain=np.ones((3, 1, 3)), with_clip_gain=np.ones((3, 1, 3)))
        entries = diagnostics(arrays)['Affection']
        self.assertEqual(entries['face_high_others_low']['with_clip']['eligible_people'], 1)
        self.assertEqual(entries['face']['score_only']['eligible_people'], 2)
        self.assertEqual(entries['full']['score_only']['eligible_people'], 3)
        arrays['reliable'][:] = False
        self.assertIsNone(diagnostics(arrays)['Affection']['face']['score_only']['image_mean_actual_gain'])


if __name__ == '__main__':
    unittest.main()
