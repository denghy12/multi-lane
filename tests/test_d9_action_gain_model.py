import unittest

import numpy as np

from scripts.emotic.d9_action_gain_model import (ACTIONS, FEATURES, OBJECTIVES, choose_actions,
                                                  fit_selector, predict_scores, restore_selector)


class TestActionGainSelector(unittest.TestCase):
    def test_negative_gains_and_ties_keep_fixed(self):
        scores = np.full((3, ACTIONS), -0.001)
        scores[:, 0] = 0
        scores[1, 5] = 0
        scores[2, 7:9] = 0.002
        np.testing.assert_array_equal(choose_actions(scores), [0, 0, 7])

    def test_constant_gains_are_usable_without_evaluation_labels(self):
        rng = np.random.default_rng(15)
        x = rng.normal(size=(12, FEATURES))
        new_x = rng.normal(size=(5, FEATURES))
        gains = np.zeros((len(x), ACTIONS))
        gains[:, 1:] = -0.1
        gains[:, 3] = 0.05
        for objective in OBJECTIVES:
            model, info = fit_selector(x, gains, objective=objective, steps=2)
            scores = predict_scores(model, new_x)
            restored = restore_selector(model.state_dict(), objective)
            np.testing.assert_array_equal(predict_scores(restored, new_x), scores)
            np.testing.assert_allclose(scores, np.tile(gains[0], (len(new_x), 1)), atol=1e-14)
            np.testing.assert_array_equal(choose_actions(scores), np.full(len(new_x), 3))
            self.assertEqual(info['images'], len(x))
            self.assertEqual(len(info['loss_trace']), 2)

    def test_opposite_actions_are_learned_from_image_features(self):
        x = np.zeros((12, FEATURES))
        x[:, :32] = np.repeat([-1., 1.], 6)[:, None]
        gains = np.full((len(x), ACTIONS), -.03)
        gains[:, 0] = 0
        gains[:, 1] = .02 * x[:, 0]
        gains[:, 2] = -.02 * x[:, 0]
        # Every TRAIN image carries equal weight regardless of its number of people.
        model, _ = fit_selector(x, gains, steps=40)
        first, last = choose_actions(predict_scores(model, x[[0, -1]]))
        self.assertEqual((first, last), (2, 1))
        with self.assertRaises(ValueError):
            fit_selector(x, gains + 0.1, steps=1)


if __name__ == '__main__':
    unittest.main()
