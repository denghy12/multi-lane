from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.emotic.d9_class_order import ORDERS, SIZES, native_map, relabel, spec_for
from scripts.emotic.d9_order_audit import coverage


class TestClassOrder(unittest.TestCase):
    names = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')

    def test_orders_independent_of_training_rng_and_schedule(self):
        before = np.random.get_state()
        result = []
        for tag, seed in ORDERS.items():
            ids = list(range(26)) if seed is None else np.random.default_rng(seed).permutation(26).tolist()
            for protocol, sizes in SIZES.items():
                plan = spec_for(protocol, tag, self.names)
                self.assertEqual(plan['train_seed'], 1)
                self.assertEqual(plan['slot_to_id'], ids)
                self.assertEqual([len(task['slots']) for task in plan['tasks']], list(sizes))
                self.assertEqual(sum([t['canonical_ids'] for t in plan['tasks']], []), ids)
                self.assertEqual(plan['tasks'][-1]['seen_ids'], ids)
                np.testing.assert_array_equal(np.asarray(ids)[plan['id_to_slot']], np.arange(26))
            result.append(tuple(ids))
        self.assertEqual(len(set(result)), 3)
        for a, b in zip(before, np.random.get_state()):
            np.testing.assert_equal(a, b)

    def test_round_trip_multilabel_and_text(self):
        dataset = SimpleNamespace(classes=self.names, targets=[[1, 6, 17], [0, 25], [6]])
        for tag in ('R1', 'R2'):
            plan = spec_for('b5c3', tag, self.names)
            mapped = relabel(dataset, plan)
            self.assertEqual(dataset.targets, [[1, 6, 17], [0, 25], [6]])
            for old, new in zip(dataset.targets, mapped.targets):
                self.assertEqual(sorted(mapped.classes[i] for i in new), [self.names[i] for i in old])
            for task in plan['tasks']:
                self.assertEqual([self.names[i] for i in task['canonical_ids']],
                                 [mapped.classes[i] for i in task['slots']])
            with self.assertRaises(ValueError):
                relabel(mapped, plan)
            other = deepcopy(plan)
            other['tasks'][1]['canonical_ids'].reverse()
            with self.assertRaises(ValueError):
                relabel(dataset, other)

    def test_reject_fold_overlap_and_unverified_roster(self):
        manifest = dict(mode='formal', seed=1, n_folds=7, task_sizes=SIZES['b5c3'],
                        folds=[dict(fold=f, holdout_images=['same']) for f in range(7)],
                        all_image_ids=['same'])
        with self.assertRaises(ValueError):
            native_map(manifest, 'b5c3')
        manifest['folds'] = [dict(fold=f, holdout_images=[f]) for f in range(7)]
        manifest['all_image_ids'] = list(range(7))
        with self.assertRaises(ValueError):
            native_map(manifest, 'b5c3')

    def test_coverage(self):
        detail = coverage(np.array([[True, False], [True, False]]))
        self.assertEqual((detail['min_pos'], detail['min_neg']), (0, 0))
        with self.assertRaises(ValueError):
            coverage(np.empty((0, 2)))
