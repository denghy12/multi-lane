import unittest

import numpy as np
from scipy.special import expit, logit

from scripts.emotic.d9_clip_face_signal_stats import analyze


def example():
    # First image has two scored people; the second person's Face is masked.
    inverse = np.array([0,0,1,2,3,4,5])
    targets = np.zeros((7, 5))
    targets[[0,2,3], 0] = 1
    fixed = np.zeros_like(targets)
    action = fixed.copy()
    action[:, 0] = .2
    reliable = np.array([True,False,True,True,True,True,False])
    action[~reliable] = fixed[~reliable]
    views = np.zeros((7, 5, 3))
    views[:, 0, :2] = logit(.25)
    views[:, 0, 2] = logit(.75)
    rows = dict(image_ids=np.arange(6), sample_ids=np.arange(7), inverse=inverse,
                reliable=reliable, targets=targets, fixed_logits=fixed, face_logits=action,
                probs=expit(views), branch_logits=views)
    teacher = np.full((6, 5), .25)
    teacher[:3, 0] = .75
    return rows, teacher


class FaceSignalTest(unittest.TestCase):
    def test_original_grain_and_action_are_independent_of_labels(self):
        rows, teacher = example()
        result, arrays = analyze(rows, teacher, smoke=True)
        self.assertEqual(result['eligible_images'], 5)
        self.assertEqual((result['closer']['n'], result['closer']['wins']), (3, 3))
        self.assertEqual((result['other']['n'], result['other']['wins']), (2, 0))
        self.assertEqual(result['benefit_rate_difference'], 1.)
        gain = arrays['bce_gain']
        self.assertAlmostEqual(gain[0], gain[1] / 2)  # Ineligible person still contributes to denominator.
        self.assertEqual(gain[5], 0.)
        np.testing.assert_array_equal(arrays['choose_face'], [True,True,True,False,False,False])
        flipped = {**rows, 'targets': 1 - rows['targets']}
        _, other = analyze(flipped, teacher, smoke=True)
        np.testing.assert_array_equal(other['policy_logits'], arrays['policy_logits'])

    def test_stratum_singletons_and_probability_fallback(self):
        rows, teacher = example()
        rows['fold_ids'] = np.arange(6)
        report, direct = analyze(rows, teacher, smoke=True)
        self.assertEqual(report['permutation']['movable_eligible_images'], 0)
        self.assertEqual(report['permutation']['one_sided_p'], 1.)
        self.assertAlmostEqual(report['permutation']['policy_bce_minus_shuffled'], 0.)
        del rows['branch_logits']
        _, fallback = analyze(rows, teacher, smoke=True)
        np.testing.assert_allclose(fallback['nonface_prob'], direct['nonface_prob'], atol=1e-14)

    def test_no_disagreement_has_no_signal_and_preserves_fixed_policy(self):
        rows, teacher = example()
        rows['probs'][:] = .5
        rows['branch_logits'][:] = 0.
        report, arrays = analyze(rows, teacher, smoke=True)
        self.assertIsNone(report['benefit_rate_difference'])
        self.assertIsNone(report['permutation']['one_sided_p'])
        self.assertIsNone(report['benefit_rate_difference_ci95'])
        np.testing.assert_array_equal(arrays['policy_logits'], rows['fixed_logits'])


if __name__ == '__main__':
    unittest.main()
