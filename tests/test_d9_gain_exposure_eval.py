import unittest

import numpy as np

from scripts.emotic.d9_gain_exposure_eval import evaluate, order_rows, per_image_errors


class ExposureEvaluationTests(unittest.TestCase):
    def test_id_order_and_duplicates(self):
        np.testing.assert_array_equal(order_rows(['x', 'z', 'y'], ['y', 'x', 'z']), [2, 0, 1])
        with self.assertRaises(ValueError):
            order_rows(['x', 'x'], ['x', 'y'])

    def test_feasible_error_excludes_unavailable_face_actions(self):
        true = np.zeros((2, 17))
        predicted = np.zeros_like(true)
        predicted[:, 9:] = 2.
        valid = np.ones_like(true, dtype=bool)
        valid[0, 9:] = False
        error = per_image_errors(predicted, true, valid)
        np.testing.assert_array_equal(error['mae'], [1., 1.])
        np.testing.assert_array_equal(error['available_mae'], [0., 1.])
        np.testing.assert_array_equal(error['available_mse'], [0., 2.])

    def test_perfect_relative_predictions_and_equal_image_weight(self):
        ids = np.array(['a', 'b', 'c'])
        owner = np.array([1, 0, 0, 2])
        y = np.array([[1, 1, 0, 0, 1], [1, 0, 0, 1, 1], [0, 1, 1, 0, 0], [0, 0, 1, 0, 1]])
        logits = np.zeros((4, 17, 5))
        logits[:, 1] = (2*y - 1) * np.array([-2., -1., -2., 1.])[:, None]
        names = np.array(['fixed'] + [f'person_{i}' for i in range(8)] + [f'face_{i}' for i in range(8)])
        archive = dict(image_ids=ids, sample_ids=np.arange(4), inverse=owner, labels=y, logits=logits,
                       action_names=names, scored_n=np.array([2, 1, 1]), roster_n=np.array([2, 1, 1]),
                       roster_reliable=np.array([True, True, False, False]))
        losses = np.logaddexp(0., -logits[:, 1] * (2*y - 1)).mean(1)
        gain = np.log(2.) - np.bincount(owner, weights=losses) / [2, 1, 1]
        true = np.zeros((3, 17))
        true[:, 1] = gain
        s, a = evaluate(archive, ids[::-1], {'seen': np.zeros_like(true), 'unseen': true[::-1]},
                        {'seen': 0, 'unseen': 1}, draws=3)
        np.testing.assert_array_equal(a['unseen_action'], [0, 0, 1])
        self.assertAlmostEqual(s['prediction_error']['unseen']['mae'], 0., places=14)
        self.assertLess(s['contrasts']['unseen_minus_seen']['image_bce']['estimate'], 0.)
        self.assertEqual(s['diagnostics']['seen']['inactive'], 3)
        self.assertAlmostEqual(s['methods']['image_oracle']['image_bce'],
                               s['methods']['unseen']['image_bce'])
        self.assertEqual(s['swap_movable'], 2)


if __name__ == '__main__':
    unittest.main()
