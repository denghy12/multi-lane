"""Paired center and person-preserving translated Full crops for Task 7 TRAIN."""
import hashlib

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .d9_validation_perturbations import (
    VIEW_NAMES, _CROP_SIZE, _WINDOW_OFFSETS, _fully_visible, normalize_views,
)
from .fusion_population import image_group
from .runner import dataset_view, task_indices


# Use the exact +/-8px displacements of the archived Validation capture.
_SHIFTS = dict(zip(VIEW_NAMES[2:], _WINDOW_OFFSETS[1:]))


def direction_order(seed, epoch):
    """Balance first choices within each four-epoch block. Epochs start at zero."""
    if epoch < 0:
        raise ValueError("Epoch indices must be nonnegative")
    block, position = divmod(epoch, len(_SHIFTS))
    def priority(name):
        return hashlib.sha256(f"d9-shift-rank:{seed}:{block}:{name}".encode()).digest()

    cycle = sorted(_SHIFTS, key=priority)
    return tuple(cycle[position:] + cycle[:position])


def _pair(image, bbox, order):
    resized = TF.resize(image, 256, interpolation=InterpolationMode.BICUBIC)
    width, height = resized.size
    x = round((width - _CROP_SIZE) / 2)
    y = round((height - _CROP_SIZE) / 2)
    center = TF.pil_to_tensor(TF.crop(resized, y, x, _CROP_SIZE, _CROP_SIZE))
    if _fully_visible(bbox, image.size, resized.size, [(x, y)]):
        for name in order:
            dx, dy = _SHIFTS[name]
            if _fully_visible(bbox, image.size, resized.size, [(x + dx, y + dy)]):
                crop = TF.crop(resized, y + dy, x + dx, _CROP_SIZE, _CROP_SIZE)
                return torch.stack((center, TF.pil_to_tensor(crop))), name
    return torch.stack((center, center)), "center"


class Task7ShiftPairs(Dataset):
    """Return all official current-positive Task 7 people, including shift-ineligible ones."""

    def __init__(self, source, seed=1, indices=None):
        if not source.train or tuple(source.splits) != ("train",) or source.input_mode != "full":
            raise ValueError("Expected an EMOTIC Full TRAIN source")
        self.source = source
        self.class_indices = task_indices(7)
        roster = dataset_view(source, self.class_indices).indices
        self.indices = roster if indices is None else tuple(indices)
        if indices is not None and (len(set(self.indices)) != len(self.indices)
                                    or not set(self.indices).issubset(roster)):
            raise ValueError("Expected unique source row indices from the Task 7 TRAIN roster")
        self.seed = seed
        self.set_epoch(0)

    def set_epoch(self, epoch):
        """Set before iterating a DataLoader with nonpersistent workers."""
        self.order = direction_order(self.seed, epoch)

    @property
    def preferred_direction(self):
        return self.order[0]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.indices[index]
        sample_id = self.source.sample_ids[row]
        with Image.open(self.source.file_paths[row]) as original:
            views, direction = _pair(original.convert("RGB"), self.source.body_bboxes[row], self.order)
        labels = self.source.targets[row]
        target = torch.tensor([c in labels for c in self.class_indices], dtype=torch.float32)
        return dict(views=views, target=target, eligible=direction != "center",
                    sample_id=sample_id, image_id=image_group(sample_id), direction=direction)
