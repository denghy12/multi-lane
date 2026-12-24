"""BoLD interface to the original MULTI-LANE and three-view training code."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from multi_lane.track_a import runner as r
from multi_lane.track_a.d9_joint_data import JointEMOTIC
from multi_lane.track_a.r1_crossvit_experiment import source_runs, read
from scripts.emotic.run_r1_frozen_cross_view import input_paths

DATA = Path("datasets/BoLD/processed/single_v2")
BASE = Path("output/bold_b5c3/seed1")
SIZES = {"train": 9222, "val": 1153}
COUNTS = (4060, 3577, 2369, 4089, 2105, 2158, 1152, 1239)
VAL = (540, 798, 918, 1055, 1087, 1106, 1115, 1122)


def directory(mode):
    if mode not in ("smoke", "formal"):
        raise ValueError(mode)
    return BASE / ("smoke224" if mode == "smoke" else mode)


def recipe():
    return {v: read(p / "config.json") for v, p in source_runs(input_paths().reference_root).items()}


def ops(cfg):
    return r.build_transforms(cfg["input_normalization"], cfg["train_crop_scale"],
                              **{k: cfg[k] for k in ("input_mode", "person_transform_mode",
                                                     "person_color_jitter_strength",
                                                     "person_color_jitter_probability")})


def as_bytes(transform):
    # Preserve all PIL augmentation and worker RNG calls. Transport compact
    # uint8 over the shared memory queue, then normalize on the copy stream.
    parts = transform.transforms
    if not (isinstance(parts[-2], transforms.ToTensor) and isinstance(parts[-1], transforms.Normalize)
            and tuple(parts[-1].mean) == tuple(r.CLIP_IMAGE_MEAN)
            and tuple(parts[-1].std) == tuple(r.CLIP_IMAGE_STD)):
        raise ValueError("Expected CLIP image transforms")
    return transforms.Compose([*parts[:-2], transforms.PILToTensor()])


class Data(JointEMOTIC):
    def __init__(self, split, *, legacy=False, packed=False):
        self.train = split == "train"
        config = read(DATA / "config.json")
        if tuple(config["class_order"]) != tuple(r.CLASS_ORDER) or split not in SIZES:
            raise ValueError("BoLD class order or split")
        with (DATA / "annotations" / f"{split}.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream]
        self.classes = list(r.CLASS_ORDER)
        self.file_paths = [str(DATA / row["image_path"]) for row in rows]
        self.sample_ids = [row["sample_id"] for row in rows]
        self.images = [row["image_id"] for row in rows]
        self.movies = [row["movie_id"] for row in rows]
        self.folds = np.array([row["fold"] if self.train else -1 for row in rows])
        self.targets = [row["target_indices"] for row in rows]
        self.body_bboxes = [row["body_bbox"] for row in rows]
        self.face_records = rows
        self.face_training_valid = [row["valid_face"] and not row["ambiguous_match"] for row in rows]
        self.face_reliable = [row["face_reliable"] for row in rows]
        if len(set(self.sample_ids)) != len(rows) or len(rows) != SIZES[split]:
            raise ValueError("BoLD people changed")
        for i, row in enumerate(rows):
            if (row["row_index"] != i or row["split"] != split or not row["valid_person"]
                    or row["fold"] != config["movie_folds"].get(row["movie_id"])
                    or row["target_indices"] != [j for j, y in enumerate(row["scores"]) if y >= .5]
                    or row["sample_id"] != row["image_id"] + "#person=" + str(row["person_id"])):
                raise ValueError(row["sample_id"])
        self.legacy = legacy
        if legacy:
            self.transform = r.build_transforms("none")[0 if self.train else 1]
            return
        configs = recipe()
        self.person_crop_margin = configs["person"]["person_crop_margin"]
        self.transforms_by_view = {}
        for view, cfg in configs.items():
            aug, stable = ops(cfg)
            if packed:
                aug, stable = as_bytes(aug), as_bytes(stable)
            self.transforms_by_view[view] = (aug if self.train else stable, stable)

    def __getitem__(self, index):
        if not self.legacy:
            return super().__getitem__(index)
        with Image.open(self.file_paths[index]) as image:
            x = self.transform(image.convert("RGB"))
        y = torch.zeros(26, dtype=torch.long)
        y[self.targets[index]] = 1
        return x, y

    def people(self, t, fold=None, smoke=False):
        cols = set(r.task_indices(t))
        ids = [i for i, y in enumerate(self.targets) if cols.intersection(y)]
        if not self.train or len(ids) != COUNTS[t]:
            raise ValueError(f"unexpected TRAIN roster task {t} ({len(ids)})")
        if smoke:
            # Preserve whole-movie assignment. Use the same people for both methods.
            ids = sorted(i for f in range(7) for i in [k for k in ids if self.folds[k] == f][:32])
        use = [i for i in ids if self.folds[i] != fold]
        if fold is not None and (len(use) == len(ids) or
                set(self.movies[i] for i in use) & {self.movies[i] for i in ids if self.folds[i] == fold}):
            raise ValueError("Invalid held-out movie group")
        return use, len(ids)


def unpack_image(pixels, mean, std):
    return pixels.float().div_(255.).sub_(mean).div_(std)


class PackedLoader:
    _copy_stream = None

    def __init__(self, *args, **kwargs):
        self.loader = DataLoader(*args, **kwargs)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        # Avoid creating a fresh per-stream allocation pool every epoch.
        if PackedLoader._copy_stream is None:
            PackedLoader._copy_stream = torch.cuda.Stream()
        copy = PackedLoader._copy_stream
        mean = torch.tensor(r.CLIP_IMAGE_MEAN, device="cuda").view(1, 3, 1, 1)
        std = torch.tensor(r.CLIP_IMAGE_STD, device="cuda").view(1, 3, 1, 1)
        copy.wait_stream(torch.cuda.current_stream())
        pending = None
        for images, y in self.loader:
            with torch.cuda.stream(copy):
                batch = {k: unpack_image(v.cuda(non_blocking=True), mean, std)
                         if v.dtype == torch.uint8 else v for k, v in images.items()}
                event = copy.record_event()
            if pending is not None:
                yield self.ready(*pending)
            pending = (batch, y, event)
        if pending is not None:
            yield self.ready(*pending)

    @staticmethod
    def ready(batch, y, event):
        stream = torch.cuda.current_stream()
        stream.wait_event(event)
        for x in batch.values():
            if x.is_cuda:
                x.record_stream(stream)
        return batch, y
