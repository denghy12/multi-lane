import unittest

import numpy as np
from scipy.special import expit

from scripts.emotic import d9_prob_channel_policy as policy
from scripts.emotic.d9_prob_channel_eval import evaluate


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

    def test_evaluation_joins_scored_people_and_weights_originals_equally(self):
        counts = np.array([1, 3, 2, 3])
        owner = np.repeat(np.arange(len(counts)), counts)
        rows = np.array([0, 1, 2, 5, 6, 7, 8])
        rng = np.random.default_rng(4)
        z = rng.normal(size=(len(owner), 17, 5))
        y = rng.integers(2, size=(len(rows), 5))
        risks = []
        for i in range(len(counts)):
            scored = owner[rows] == i
            p = expit(z[rows[scored]])
            labels = y[scored, None, :]
            risks.append(-(labels*np.log(p) + (1-labels)*np.log1p(-p)).mean((0, 2)))
        b = dict(image_ids=np.arange(len(counts)), roster_logits=z, score_rows=rows, labels=y,
                 logits=z[rows], inverse=owner[rows], image_loss=np.array(risks),
                 roster_n=counts, roster_reliable=np.ones(len(owner), bool), sample_ids=rows)
        shared = 1
        selected = np.array([2, 3, 4, 5])
        estimated_gain = np.array([.03, .04, .01, .02])
        decisions = dict(switched=np.full(len(counts), shared), greedy=selected, q_logits=z[:, 0],
                         estimated_gain=estimated_gain)
        result, predictions = evaluate(b, decisions, shared, draws=3)
        np.testing.assert_array_equal(predictions['greedy_logits'], z[rows, selected[owner[rows]]])
        expected = np.mean([risk[a] for risk, a in zip(risks, selected)])
        self.assertAlmostEqual(result['methods']['greedy']['image_bce'], expected)
        np.testing.assert_allclose(result['intervals']['policy']['BCE_minus_swap'], 0., atol=1e-12)
        self.assertEqual(result['movable'], 2)
        first = result['greedy_gain_quartiles_descending'][0]
        self.assertEqual(first['predicted'], estimated_gain[1])
        self.assertAlmostEqual(first['actual'], risks[1][shared] - risks[1][selected[1]])


if __name__ == '__main__':
    unittest.main()
