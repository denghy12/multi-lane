import unittest

import numpy as np
from scripts.emotic.d9_cocoer_full_gate_metrics import METHODS, summarize


class FullGateComparisonTest(unittest.TestCase):
    def test_conditional_gains_and_paired_interaction(self):
        # Two scored images, one containing two targets. A visible unscored
        # bystander must have no influence on either method's comparison.
        head = dict(roster_ids=np.array(['a', 'b', 'c', 'd']),
                    image_ids=np.array(['x', 'y', 'x', 'z']),
                    row_ids=np.array([5, 2, 0, -1]),
                    targets26=np.zeros((4,26), dtype=np.int8))
        head['targets26'][[0, 2], 0] = 1
        head['targets26'][1, 1] = 1
        for method in METHODS:
            head[method] = np.zeros((4,5))
        head['fixed_on'][:,0] = [1, -1, 2, 100]
        head['gate_on'][:,0] = [-1, 2, 1, -100]
        report = summarize([head], draws=100)
        self.assertEqual((report['stages'][0]['images'],report['stages'][0]['people']), (2,3))
        result = report['final_comparisons']
        self.assertEqual(result['gate_off_minus_fixed_off']['mAP'], dict(delta=0., ci95=[0.,0.]))
        self.assertLess(result['gate_on_minus_fixed_on']['mAP']['delta'], 0.)
        for metric in ('mAP','image_bce'):
            # With identical off predictions, each resampled interaction must
            # equal the corresponding on-arm difference, including its interval.
            for key in ('delta','ci95'):
                np.testing.assert_allclose(result['interaction'][metric][key],
                                           result['gate_on_minus_fixed_on'][metric][key], atol=1e-12)
        loss = lambda z: np.logaddexp(0., z)
        # At x, two class-0 positives. At y, one class-0 negative.
        expected = ((loss(1)-loss(-1) + loss(-1)-loss(-2))/2. + loss(2)-loss(-1))/10.
        self.assertAlmostEqual(result['interaction']['image_bce']['delta'], expected)
