import unittest

import numpy as np

from scripts.emotic.d9_vi_schedules import SIZES, check_people, columns, holdout_map


class ScheduleTest(unittest.TestCase):
    def test_all_classes_once(self):
        for name, sizes in SIZES.items():
            self.assertEqual(sum([columns(name,t) for t in range(len(sizes))],[]),list(range(26)))

    def test_reject_extra_or_zero(self):
        spec = {'all_score_ids':['a']}
        check_people(['a'],np.array([[1,0]]),spec)
        with self.assertRaises(ValueError):
            check_people(['a'],np.zeros((1,2)),spec)
        with self.assertRaises(ValueError):
            check_people(['a','b'],np.ones((2,2)),spec)

    def test_original_cannot_cross_folds(self):
        m = dict(all_image_ids=list(range(7)),
                 folds=[dict(fold=i,holdout_images=[i]) for i in range(7)])
        self.assertEqual(len(holdout_map(m)),7)
        m['folds'][1]['holdout_images'].append(0)
        with self.assertRaises(ValueError):
            holdout_map(m)
