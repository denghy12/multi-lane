import random
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.emotic.d9_balanced_batches import PairedAugmentations, batch_label_counts, make_batches


class RandomViews:
    def __len__(self):
        return 9

    def __getitem__(self, index):
        return torch.tensor([random.random(), np.random.random(), torch.rand(()).item()])


class BalancedBatchesTest(unittest.TestCase):
    def test_random_reproduces_history_and_full_coverage_is_noop(self):
        labels = np.ones((10, 2), dtype=bool)
        generator = torch.Generator().manual_seed(10002)
        reference = [b.tolist() for b in DataLoader(range(10), batch_size=4, shuffle=True, generator=generator)]
        for mode in ('random', 'balanced'):
            self.assertEqual(make_batches(labels, 4, 10002, mode), reference)

    def test_swap_preserves_singletons_and_total_labels_and_people(self):
        labels = np.zeros((10, 4), dtype=bool)
        random_batches = make_batches(labels, 4, 11, 'random')
        for row in random_batches[0]:
            labels[row, 0] = True
        labels[random_batches[0][0], 2] = True
        labels[:, 1] = True
        # A singleton and an absent class necessarily still have missing batches.
        improved = make_batches(labels, 4, 11, 'balanced')
        self.assertEqual([len(rows) for rows in improved], [4, 4, 2])
        self.assertEqual(sorted(sum(improved, [])), list(range(10)))
        before = batch_label_counts(labels, random_batches)
        after = batch_label_counts(labels, improved)
        self.assertTrue(np.all(after[before > 0] > 0))
        self.assertTrue(np.all(after[:, 0] > 0))
        self.assertTrue(np.array_equal(before.sum(0), after.sum(0)))
        self.assertEqual(improved, make_batches(labels, 4, 11, 'balanced'))

    def test_augmentation_invariant_to_workers_order_and_isolated_from_global_rng(self):
        ids = [f'image/person-{i}' for i in range(9)]
        ds = PairedAugmentations(RandomViews(), ids, seed=1, task=0, epoch=1)
        before = torch.get_rng_state()
        rng_python, rng_numpy = random.getstate(), np.random.get_state()
        ref = torch.stack([ds[i] for i in range(len(ds))])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(rng_python, random.getstate())
        np.testing.assert_equal(rng_numpy, np.random.get_state())
        reversed_loader = DataLoader(ds, sampler=list(reversed(range(9))), batch_size=4, num_workers=2)
        self.assertTrue(torch.equal(ref, torch.cat(list(reversed_loader)).flip(0)))
        next_epoch = PairedAugmentations(RandomViews(), ids, 1, 0, 2)
        self.assertFalse(torch.equal(ref[0], next_epoch[0]))


if __name__ == '__main__':
    unittest.main()
