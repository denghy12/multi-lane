import unittest

import numpy as np
from scipy.special import expit

from scripts.emotic import d9_prob_channel_policy as policy


def miniature(size=12):
    rng = np.random.default_rng(91)
    people = size * 2
    native = rng.normal(size=(people, 5, 3))
    reliable = np.arange(people) % 3 != 0
    fixed = policy.probability_features(native, reliable)[:, :, 0]
    logits = np.repeat(fixed[:, None, :], 17, axis=1)
    logits[:, 1, :] += .1
    logits[:, 2, :] -= .1
    rows = np.arange(0, people, 2)
    return dict(roster_native_logits=native, roster_reliable=reliable,
                roster_logits=logits, roster_inverse=np.repeat(np.arange(size), 2),
                score_rows=rows, labels=(native[rows, :, 0] > 0).astype(int),
                image_ids=np.arange(size))


class TestProbabilityPolicy(unittest.TestCase):
    def test_risks_weight_all_visible_people_and_tie_to_fixed(self):
        b = miniature(2)
        self.assertEqual(policy.checks(b)['self_fixed_images'], 2)
        z = b['roster_logits']
        q = expit(z[:, 0])
        q[1] = 1
        r = policy.expected_risk(z, q, b['roster_inverse'], 2)
        prob = expit(z[:2, 1])
        expected = -(q[:2] * np.log(prob) + (1 - q[:2]) * np.log1p(-prob)).mean()
        self.assertAlmostEqual(r[0, 1], expected)
        self.assertEqual(policy._best(np.ones((2, 17))).tolist(), [0, 0])

    def test_held_image_targets_do_not_train_own_q_and_routing_needs_no_labels(self):
        b = miniature()
        fit, report, oof = policy.fit_policy(b)
        self.assertEqual(sum(f['held'] for f in report['fold_sizes']), len(b['image_ids']))
        held = oof['fold'] == 0
        changed = dict(b, labels=b['labels'].copy())
        changed['labels'][held] = 1 - changed['labels'][held]
        _, _, repeat = policy.fit_policy(changed)
        np.testing.assert_array_equal(oof['q_logits'][held[b['roster_inverse']]],
                                      repeat['q_logits'][held[b['roster_inverse']]])
        a = policy.apply_policy(fit, b)
        public = {k: v for k, v in b.items() if k not in ('score_rows', 'labels')}
        for key, values in policy.apply_policy(fit, public).items():
            np.testing.assert_array_equal(values, a[key])

    def test_common_is_retained_below_or_at_threshold(self):
        risks = np.zeros((3, 17))
        risks[:, 1] = [-.00051, -.00050, -.00049]
        greedy, selected, _ = policy._switch(risks, 0, .0005)
        np.testing.assert_array_equal(greedy, [1, 1, 1])
        np.testing.assert_array_equal(selected, [1, 0, 0])
        np.testing.assert_array_equal(policy._switch(risks, 0, None)[1], [0, 0, 0])


if __name__ == '__main__':
    unittest.main()
