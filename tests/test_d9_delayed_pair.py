from collections import Counter
import unittest

from scripts.emotic.d9_delayed_schedule import DelayedSchedule


class DelayedPairTest(unittest.TestCase):
    def test_budget_by_person_and_global_original(self):
        keys = [f'img{n}' for n in range(40) for _ in range(1+n%3)]
        prior = {'img2', 'img4', 'img6'}
        plan = DelayedSchedule(keys, prior, 3, 5, 1)
        self.assertEqual(len(plan.images),4)
        self.assertFalse(set(plan.images) & prior)
        held = {i for i,k in enumerate(keys) if k in plan.images}
        self.assertEqual(held,set(plan.positions))
        totals = Counter()
        for epoch in range(1,31):
            counts = plan.counts(epoch,len(keys))
            self.assertEqual(sum(counts.values()),len(keys))
            expected = 0 if epoch<=5 else 2 if epoch<=10 else 1
            self.assertTrue(all(counts[i]==expected for i in held))
            totals.update(counts)
        self.assertEqual(totals, Counter({i:30 for i in range(len(keys))}))

    def test_deterministic_after_restart(self):
        keys = [str(i) for i in range(50)]
        first = DelayedSchedule(keys,set(),1,5,1)
        second = DelayedSchedule(keys,set(),1,5,1)
        self.assertEqual(first.positions,second.positions)
        self.assertEqual(first.maps,second.maps)

    def test_refuses_previously_seen_fallback(self):
        with self.assertRaisesRegex(ValueError,'unseen'):
            DelayedSchedule(['x','y'],{'x','y'},0,1,1)
