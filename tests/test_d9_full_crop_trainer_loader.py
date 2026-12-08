"""The Full-only loop uses the historical worker sequence and discards auxiliary pixels."""

import hashlib
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from multi_lane.track_a.d9_full_crop_data import CROP_COUNT_NAMES
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from multi_lane.track_a.runner import LabelView
from scripts.emotic.d9_balanced_batches import make_batches
from scripts.emotic.d9_balanced_full_train import historical_batches


class TinyViews(Dataset):
    def __init__(self):
        self.sample_ids = [f'person-{i}' for i in range(10)]

    def set_epoch(self, task, epoch):
        self.task, self.epoch = task, epoch

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, i):
        views = {view: torch.rand((2,)) for view in ('full', 'person', 'face')}
        counts = torch.zeros(len(CROP_COUNT_NAMES), dtype=torch.int64)
        counts[0] = 1
        views['crop_counts'] = counts
        return views, torch.tensor([i % 2])


class FullCropLoaderTest(unittest.TestCase):
    def test_full_rows_match_joint_workers_and_epoch_records_actual_order(self):
        source = TinyViews()
        config = dict(workers=2, batch_size=4)
        dataset = LabelView(source, range(len(source)), [0], include_sample_id=True)
        generator = torch.Generator().manual_seed(2)
        reference = DataLoader(dataset, batch_size=4, shuffle=True, generator=generator,
                               num_workers=2, pin_memory=True, prefetch_factor=1, worker_init_fn=single_thread_worker)
        full, labels, ids = [], [], []
        for views, target, people in reference:
            full.append(views['full'])
            labels.append(target)
            ids.extend(people)
        order = np.concatenate(make_batches(np.ones((len(source), 1)), 4, 2, 'random')).tolist()
        audit = {}
        rows = list(historical_batches(dataset, source.sample_ids, config, 0, 1, 2, order, audit))
        self.assertTrue(torch.equal(torch.cat([x for x, _ in rows]), torch.cat(full)))
        self.assertTrue(torch.equal(torch.cat([y for _, y in rows]), torch.cat(labels)))
        self.assertEqual((0, 1), (source.task, source.epoch))
        self.assertEqual(audit['crop_counts'][CROP_COUNT_NAMES[0]], len(source))
        self.assertEqual(audit['observed_order_ids_sha256'], hashlib.sha256('\n'.join(ids).encode()).hexdigest())


if __name__ == '__main__':
    unittest.main()
