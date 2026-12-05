import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from multi_lane.track_a.runner import TASK_SIZES, task_indices
from scripts.emotic.d9_full_train_oof_eight_stage1 import load_partition
from scripts.emotic.d9_sample_training import image_key


class OriginalFoldTests(unittest.TestCase):
    def test_rejects_later_task_with_different_holdout_for_same_original(self):
        images = [f'train:image-{fold}.jpg' for fold in range(5)]
        ids = [f'{image}#person={person}' for image in images for person in range(2)]
        every_class = tuple(range(sum(TASK_SIZES)))
        some_classes = (*task_indices(0), *task_indices(3))
        source = SimpleNamespace(sample_ids=ids, targets=[every_class, some_classes] * 5)
        folds = [dict(fold=fold, holdout_images=[image], task_holdouts={})
                 for fold, image in enumerate(images)]
        tasks = {}
        for task in range(len(TASK_SIZES)):
            selected = [person for person, labels in zip(ids, source.targets)
                        if set(task_indices(task)).intersection(labels)]
            tasks[str(task)] = dict(all_image_ids=images, all_score_ids=selected,
                                    official_images=len(images), official_people=len(selected))
            for row, image in zip(folds, images):
                held = [person for person in selected if image_key(person) == image]
                row['task_holdouts'][str(task)] = dict(
                    holdout_images=[image], holdout_score_ids=held, holdout_people=len(held),
                    train_images=len(images) - 1, train_people=len(selected) - len(held))
        manifest = dict(mode='formal', seed=1, task_count=len(TASK_SIZES), task_sizes=list(TASK_SIZES),
                        n_folds=len(folds), all_image_ids=images, tasks=tasks, folds=folds)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'folds.json'
            path.write_text(json.dumps(manifest))
            _, assignment, cohorts = load_partition(path, 'formal', source)
            self.assertEqual(assignment, {image: fold for fold, image in enumerate(images)})
            self.assertEqual([len(cohort) for cohort in cohorts], [10, 5, 5, 10, 5, 5, 5, 5])

            # Counts, legal labels and the five-fold union are still correct
            # after the swap, but the two originals change roles for Task 3.
            first, second = (row['task_holdouts'] for row in folds[:2])
            first['3'], second['3'] = second['3'], first['3']
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, r'Task 3 fold 0 changes the locked original assignment'):
                load_partition(path, 'formal', source)
