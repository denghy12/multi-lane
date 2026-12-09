import unittest

import numpy as np
import torch

from scripts.emotic.d9_pca_width_fit import WidthGate
from scripts.emotic.d9_prob_channel_source import _candidates
from scripts.emotic import d9_residual_fit as fit


class ResidualFitTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        heads = torch.from_numpy(rng.normal(0., .03, (3, 5, 512)))
        biases = torch.from_numpy(rng.normal(0., .2, (3, 5)))
        self.model = WidthGate(128, heads, biases).requires_grad_(False).eval()
        people = rng.normal(size=(5, 3, 512))
        owners = np.array([0, 0, 1, 1, 1])
        flags = np.array([True, False, False, True, True])
        ids = np.arange(2)
        rows = np.array([0, 3, 2])  # Unscored roster members and nonconsecutive scoring positions.
        names, logits, _ = _candidates(self.model, people, flags, owners, ids)
        self.b = dict(image_ids=ids, roster_cls=people, roster_reliable=flags, roster_inverse=owners,
                      inverse=owners[rows], score_rows=rows, roster_logits=logits, action_names=names,
                      labels=rng.integers(2, size=(len(rows), 5)))
        self.actions = np.array([3, 12])
        self.features = fit.prepare_features(self.model, self.b, self.actions)

    def test_fixed_action_mask_and_zero_initialization(self):
        rows = self.b['score_rows']
        expected = self.b['roster_logits'][rows, self.actions[self.b['inverse']]]
        self.assertTrue((self.features.weights[2, 2] == 0).all())
        z = fit.predict(self.model, self.features, fit.new_models())
        np.testing.assert_allclose(z['baseline'], expected, atol=1e-9, rtol=0)
        np.testing.assert_array_equal(z['hard'], z['baseline'])
        np.testing.assert_array_equal(z['soft'], z['baseline'])

    def test_paired_optimization_and_checkpoint_replay(self):
        q = 1. - self.b['labels']
        correction, trace = fit.fit_models(self.model, self.features, self.b, q, smoke=True)
        self.assertEqual(trace['parameters_per_arm'], 3 * 2 * 512 * 4)
        z = fit.predict(self.model, self.features, correction)
        self.assertGreater(np.max(np.abs(z['hard'] - z['soft'])), 1e-9)
        for key in ('hard', 'soft'):
            loss = np.logaddexp(0., np.where(self.b['labels'], -z[key], z[key])).mean(1)
            expected = (loss[0] + loss[1:].mean()) / 2.
            self.assertAlmostEqual(trace['arms'][key]['final_true_image_bce'], expected, places=12)
            self.assertEqual(trace['arms'][key]['zero_start_logit_max_abs'], 0.)
        clone = fit.new_models()
        clone.load_state_dict(correction.state_dict())
        for key, v in fit.predict(self.model, self.features, clone).items():
            np.testing.assert_array_equal(v, z[key])


if __name__ == '__main__':
    unittest.main()
