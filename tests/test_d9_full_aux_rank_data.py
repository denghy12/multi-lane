import hashlib
from itertools import islice
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from multi_lane.track_a.d9_full_aux_rank_data import Task7FullAuxPairs, build_historical_loader
from multi_lane.track_a.d9_joint_data import JointEMOTIC, build_joint_source
from multi_lane.track_a.d9_shift_rank_data import Task7ShiftPairs
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from multi_lane.track_a.runner import LabelView, build_transforms, set_seed, task_indices
from scripts.emotic.run_r1_frozen_cross_view import input_paths


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy()).hexdigest()


def compare_loaders(dataset, epoch, batch_size, workers, batches=None):
    # Reference: same LabelView, RandomSampler, generator, and worker settings used by
    # run_d9_relation_training.train_epoch (the fixed arm has no custom sampler).
    seed = dataset.seed + 70000 + epoch
    set_seed(seed, tf32=True)
    history = LabelView(dataset.source, dataset.indices, task_indices(7), include_sample_id=True)
    reference = DataLoader(history, batch_size=batch_size, shuffle=True,
                           generator=torch.Generator().manual_seed(seed), num_workers=workers,
                           pin_memory=True, worker_init_fn=single_thread_worker,
                           **({'prefetch_factor': 1} if workers else {}))
    old = [(list(ids), digest(data['full']), digest(target))
           for data, target, ids in islice(reference, batches)]
    new = [(list(batch['sample_id']), digest(batch['full']), digest(batch['target']))
           for batch in islice(build_historical_loader(dataset, epoch, batch_size, workers), batches)]
    return old, new


class FullAuxDataTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / 'people.png'
        image = np.random.default_rng(41).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        Image.fromarray(image).save(path)
        source = object.__new__(JointEMOTIC)
        source.train, source.splits, source.input_mode = True, ['train'], 'face_crop'
        source.classes = list(range(26))
        source.targets = [[3], [23], [24], [25], [0, 24], [23, 25]]
        source.file_paths = [path] * 6
        source.sample_ids = [f'train:people.png#person={i}' for i in range(6)]
        source.body_bboxes = [[100, 100, 120, 120]] * 5 + [[17, 17, 239, 239]]
        source.person_crop_margin = .15
        source.face_records = [{'face_crop_bbox': [100, 100, 114, 115]}] * 6
        source.face_training_valid = source.face_reliable = [False, True] * 3
        source.transforms_by_view = dict(full=build_transforms('clip', (.05, 1.)),
            person=build_transforms('clip', (.05, 1.), 'person_crop', 'letterbox', .1, .2),
            face=build_transforms('clip', (.05, 1.), 'face_crop'))
        self.source = source
        self.dataset = Task7FullAuxPairs(source)

    def test_full_pixels_aux_pixels_and_all_rng_streams(self):
        set_seed(27, tf32=True)
        main = [self.source[i][0]['full'] for i in self.dataset.indices]
        rng = (torch.get_rng_state(), np.random.get_state(), random.getstate())
        set_seed(27, tf32=True)
        self.dataset.set_epoch(5)
        paired = [self.dataset[i] for i in range(len(self.dataset))]
        for batch, expected in zip(paired, main):
            self.assertTrue(torch.equal(batch['full'], expected))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng[0]))
        current = np.random.get_state()
        np.testing.assert_array_equal(current[1], rng[1][1])
        self.assertEqual((current[0], *current[2:]), (rng[1][0], *rng[1][2:]))
        self.assertEqual(random.getstate(), rng[2])

        # Old deterministic auxiliary implementation reads identical original RGB pixels.
        self.source.input_mode = 'full'
        prior_aux = Task7ShiftPairs(self.source)
        prior_aux.set_epoch(5)
        for i, batch in enumerate(paired):
            prior = prior_aux[i]
            for key in ('sample_id', 'image_id', 'direction', 'eligible'):
                self.assertEqual(batch[key], prior[key])
            self.assertTrue(torch.equal(batch['views'], prior['views']))
            self.assertTrue(torch.equal(batch['target'], prior['target']))

    def test_two_worker_shuffle_and_partial_batch(self):
        for epoch in (1, 2):
            old, new = compare_loaders(self.dataset, epoch, batch_size=2, workers=2)
            self.assertEqual(new, old)
            self.assertEqual([len(ids) for ids, _, _ in new], [2, 2, 1])

    @unittest.skipUnless((input_paths().data_root / 'CVPR17_Annotations.mat').is_file(),
                         'Requires the historical EMOTIC dataset and joint-source configs')
    def test_real_task7_first_two_batches_match_original_joint_loader(self):
        source = build_joint_source(input_paths(), 'train')
        dataset = Task7FullAuxPairs(source)
        old, new = compare_loaders(dataset, epoch=1, batch_size=64, workers=2, batches=2)
        self.assertEqual([len(ids) for ids, _, _ in new], [64, 64])
        self.assertEqual(old, new)
        print('Task 7 original/replay first two Full batch SHA256:', [row[1] for row in new], flush=True)
