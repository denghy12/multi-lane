"""Join each shuffled training batch to its frozen out-of-original teacher."""
from functools import lru_cache

import numpy as np
import torch

from scripts.emotic.d9_k7_consistent_fit import train_teacher
from scripts.emotic.d9_cocoer_eight_update import hard_prompt


@lru_cache(maxsize=1)
def task_table(task):
    index, face, q, _ = train_teacher(task)
    return index, face, hard_prompt(q).astype(np.float32)


def attach_teacher(batch, task):
    images, y, ids = batch
    index, face, target = task_table(task)
    rows = [index[str(person)] for person in ids]
    np.testing.assert_array_equal(face[rows], images['evidence_face_reliable'].reshape(-1).numpy())
    return dict(images, stage1_teacher=torch.from_numpy(target[rows])), y
