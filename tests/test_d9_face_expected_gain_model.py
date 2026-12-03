"""Original means, loss magnitudes and train-only standardization."""
import json
import unittest

import numpy as np

from scripts.emotic.d9_face_expected_gain_model import fit_model, make_features, predict


def fixture():
    owners = np.array([1, 0, 0])
    reliable = np.array([False, True, True])
    face = np.array([[.1] * 5, [.7] * 5, [.4] * 5])
    nonface = np.full((3, 5), .2)
    fixed = np.zeros((3, 5))
    adjusted = np.array([[0.] * 5, [2.] * 5, [-1.] * 5])
    return dict(image_ids=np.array(['a', 'b']), inverse=owners, reliable=reliable, face_prob=face,
                nonface_prob=nonface, fixed_logits=fixed, face_logits=adjusted)


class ExpectedGainModelTest(unittest.TestCase):
    def test_inference_features_and_people_grouping(self):
        rows = fixture()
        text = np.array([[.8] * 5, [.3] * 5])
        base, bn = make_features(rows)
        full, fn = make_features(rows, text)
        self.assertEqual((base.shape, full.shape), ((2, 17), (2, 27)))
        self.assertEqual(fn[:17], bn)
        np.testing.assert_array_equal(base, full[:, :17])
        np.testing.assert_allclose(base[:, 0], np.log1p([2, 1]))
        np.testing.assert_array_equal(base[:, 1], [1, 0])
        np.testing.assert_allclose(base[0, 2:17], np.repeat([.5, 1.5, .35], 5))
        np.testing.assert_allclose(full[0, 17:22], .35)
        adjusted = rows['face_logits'][1:, 0]
        expected = np.log(2.) - np.mean(np.logaddexp(0, adjusted) - .8 * adjusted)
        np.testing.assert_allclose(full[0, 22:], expected)
        np.testing.assert_array_equal(full[1, 1:], 0.)
        # These fields may have been loaded from an archive, but they must
        # never enter either inference matrix.
        rows.update(targets='poison', bce_gain='poison', choose_face='poison', eligible='poison')
        np.testing.assert_array_equal(make_features(rows, text)[0], full)
        np.testing.assert_array_equal(make_features(rows)[0], base)

    def test_magnitude_ridge_ignores_heldout_rows_and_handles_constant_features(self):
        x = np.array([[-1., 10.], [1., 10.], [300., -300.]])
        gain = np.array([-.06, .02, 1000.])
        mask = np.array([True, True, False])
        model = fit_model(x, gain, mask)
        self.assertEqual(model, fit_model(x[:2], gain[:2], mask[:2]))
        json.dumps(model, allow_nan=False)
        np.testing.assert_allclose(model['center'], [0., 10.])
        np.testing.assert_allclose(model['intercept'], [.01, .03])
        np.testing.assert_allclose(model['coefficients'], [[.008, -.024], [0., 0.]])
        values = predict(model, x)
        np.testing.assert_allclose(values[:2], [[.002, .054], [.018, .006]])
        self.assertTrue(np.all(values >= 0))
        self.assertEqual(values[-1, 1], 0.)


if __name__ == '__main__':
    unittest.main()
