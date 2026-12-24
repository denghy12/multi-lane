import unittest
import torch
from multi_lane.track_a import runner as r
from scripts.bold.data import Data, COUNTS, VAL, unpack_image


class TestBoLDProtocol(unittest.TestCase):
    def test_cohorts(self):
        train, val = Data('train'), Data('val')
        self.assertFalse(set(train.movies) & set(val.movies))
        self.assertEqual(len(set(train.folds)), 7)
        self.assertEqual(sum(train.face_reliable), 7231)
        self.assertEqual(sum(val.face_reliable), 914)
        for task in range(8):
            full, total = train.people(task)
            self.assertEqual(total, COUNTS[task])
            self.assertEqual(len(r.dataset_view(val, r.seen_indices(task))), VAL[task])
            held = []
            for f in range(7):
                use, budget = train.people(task, f)
                self.assertEqual(total, budget)
                held.extend(set(full) - set(use))
                for col in r.task_indices(task):
                    self.assertTrue(any(col in train.targets[i] for i in use))
            self.assertEqual(sorted(held), full)

    def test_no_repeated_person_in_fold_batches(self):
        from scripts.emotic.d9_equal_update_sampler import EqualUpdateSampler
        data = Data("train")
        for smoke in (True, False):
            for t in range(2 if smoke else 8):
                for fold in range(7):
                    rows, total = data.people(t, fold, smoke)
                    for epoch in range(1, 2 if smoke else 31):
                        seed = 1 + t*10000
                        gen = torch.Generator().manual_seed(seed+epoch)
                        torch.empty((), dtype=torch.int64).random_(generator=gen)
                        sampler = EqualUpdateSampler(len(rows), total, 64, gen, seed, epoch)
                        self.assertEqual(len(list(sampler)), total)
                        self.assertEqual(sampler.audit["duplicate_within_batches"], 0, (t, fold, epoch))

    def test_packed_pixels(self):
        a, b = Data('train'), Data('train', packed=True)
        mean = torch.tensor(r.CLIP_IMAGE_MEAN)[:, None, None]
        std = torch.tensor(r.CLIP_IMAGE_STD)[:, None, None]
        for i in (0, 10, 75, 100, a.face_reliable.index(False)):
            torch.manual_seed(7)
            x, t = a[i]
            torch.manual_seed(7)
            y, u = b[i]
            self.assertTrue(torch.equal(t, u))
            for k in x:
                back = unpack_image(y[k], mean, std) if y[k].dtype == torch.uint8 else y[k]
                self.assertTrue(torch.equal(back, x[k]), k)
