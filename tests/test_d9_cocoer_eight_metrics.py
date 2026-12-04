import unittest

import numpy as np
from scripts.emotic.d9_cocoer_eight_metrics import METHODS, summarize


class PrefixMetricsTest(unittest.TestCase):
    def test_mask_person_alignment_and_paired_resampling(self):
        # The annotation with ID 5 has only a Task 1 label. A visible target with
        # no official row must remain unscored even if its placeholder has positives.
        y = np.zeros((4, 26))
        y[0, 8] = y[0, 0] = y[1, 1] = y[2, 5] = y[3, 0] = 1
        heads = []
        for task, width in enumerate((5, 3)):
            rows = np.array([0, 1, 2, 3]) if task == 0 else np.array([3, 1, 0, 2])
            head = {k: v[rows] for k, v in dict(
                roster_ids=np.array(['a', 'b', 'c', 'd']), image_ids=np.array(['x','x','z','w']),
                row_ids=np.array([2, 1, 5, -1]), targets26=y).items()}
            logits = np.zeros((4, width))
            logits[2] = 1.
            for name in METHODS:
                head[name] = logits[rows]
            head['teacher_prob'] = np.full_like(logits, .3)
            heads.append(head)
        res = summarize(heads, draws=8)
        first, last = res['stages']
        self.assertEqual((first['images'], first['people'], last['images'], last['people']), (1,2,2,3))
        self.assertAlmostEqual(first['metrics']['off']['image_bce'], np.log(2.))
        expected = (np.log(2.) + np.logaddexp(0., 1.) - 1./8) / 2.
        self.assertAlmostEqual(last['metrics']['off']['image_bce'], expected)
        self.assertEqual(last['teacher']['Confidence']['teacher_positive'], 0)
        self.assertEqual(last['teacher']['Confidence']['actual_positive'], 1)
        self.assertIsNone(last['teacher']['Confidence']['precision'])
        self.assertEqual(res['final_comparisons']['own_minus_off']['mAP'], dict(delta=0., ci95=[0.,0.]))
        heads[1]['row_ids'][0] = 2
        with self.assertRaises(AssertionError):
            summarize(heads, draws=1)
