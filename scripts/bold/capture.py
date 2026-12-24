"""Extract the exact stage checkpoint's CLS for the original BoLD person rosters."""
import argparse
from collections import defaultdict
from functools import lru_cache

import numpy as np
from PIL import Image
import torch

from multi_lane.track_a import runner as r
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import read, write
from scripts.bold.data import Data, directory
from scripts.emotic.d9_full_train_oof_eight_capture import capture_pixels, cpu_readout, fold_heads
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.run_d9_relation_training import load_evaluation_model


@lru_cache(maxsize=2)
def source(split):
    return Data(split)


class Images:
    def __init__(self, data, supervised):
        self.data = data
        self.transforms = {k: v[1] for k, v in data.transforms_by_view.items()}
        slots = defaultdict(list)
        for i, key in enumerate(data.images):
            slots[key].append(i)
        self.names = sorted({data.images[i] for i in supervised})
        self.rows = [slots[key] for key in self.names]
        self.roster = np.array([i for rows in self.rows for i in rows])
        self.positions = {row: j for j, row in enumerate(self.roster)}
        if len(self.positions) != len(self.roster):
            raise ValueError("Duplicate person in roster")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        rows, d = self.rows[i], self.data
        with Image.open(d.file_paths[rows[0]]) as f:
            image = f.convert("RGB")
        return (self.names[i], self.transforms["full"](image),
                torch.stack([self.transforms["person"](d._crop_person(image, d.body_bboxes[k])) for k in rows]),
                torch.stack([self.transforms["face"](d._crop_face(image, k)) for k in rows]),
                torch.tensor([d.face_reliable[k] for k in rows], dtype=torch.bool))


def capture_path(mode, t, arm, split):
    return directory(mode)/"capture"/arm/split/f"task{t}.npz"


@torch.inference_mode()
def capture(mode, task, arm):
    root = directory(mode)/"branches"/arm
    checkpoint = root/"compact_checkpoints"/f"task{task}.pth"
    checksum = sha256_file(checkpoint)
    fold = None if arm == "full" else int(arm[4:])
    columns = (r.task_indices(task),)
    model = None
    for split in (["train", "val"] if fold is None else ["train"]):
        path = capture_path(mode, task, arm, split)
        if path.with_suffix(".json").exists():
            meta = read(path.with_suffix(".json"))
            assert meta["checkpoint"] == checksum and meta["sha256"] == sha256_file(path)
            continue
        data = source(split)
        if split == "train":
            ids, _ = data.people(task, smoke=mode == "smoke")
            if fold is not None:
                ids = [i for i in ids if data.folds[i] == fold]
        else:
            ids = list(range(len(data)))
        images = Images(data, ids)
        if fold is not None:
            assert (data.folds[images.roster] == fold).all()
        if model is None:
            model = load_evaluation_model(root, task).requires_grad_(False).eval()
        weight, bias = (v.numpy() for v in fold_heads(model, columns))
        # Read this task at introduction, including every member of an image
        # for fusion, but keep only the designated rows for the training loss.
        cls, logits = capture_pixels(model, images, columns, False, 32, 2)
        positions = np.array([images.positions[i] for i in ids])
        reliable = np.array(data.face_reliable)[images.roster]
        y = np.array([[int(c in data.targets[i]) for c in columns[0]] for i in ids], np.float32)
        np.testing.assert_allclose(np.linalg.norm(cls, axis=-1), 1., rtol=0, atol=1e-5)
        z = cpu_readout(cls[positions], reliable[positions], weight, bias, columns)
        reference = logits[positions].copy()
        reference[~reliable[positions], :, 2] = 0.
        np.testing.assert_allclose(reference, z, atol=1e-5, rtol=0)
        save_npz(path, cls=cls, head_weight=weight, head_bias=bias, branch_logits=z,
                 sample_ids=np.array(data.sample_ids)[ids], targets=y,
                 counts=np.array(list(map(len, images.rows))), roster_ids=np.array(data.sample_ids)[images.roster],
                 image_ids=np.array(images.names), roster_reliable=reliable)
        write(path.with_suffix(".json"), dict(checkpoint=checksum, sha256=sha256_file(path),
              arm=arm, split=split, task=task, scored=len(ids), visible=len(reliable),
              max_abs=float(np.max(np.abs(reference-z)))))
        print("captured", mode, task, arm, split, len(ids), len(reliable), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "formal"])
    parser.add_argument("arm")
    parser.add_argument("tasks", nargs="+", type=int)
    args = parser.parse_args()
    r.set_seed(1, True)
    torch.use_deterministic_algorithms(True)
    for t in args.tasks:
        capture(args.mode, t, args.arm)
