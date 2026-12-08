"""Six deterministic Full views of the same EMOTIC Validation person."""

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .runner import CLIP_IMAGE_MEAN, CLIP_IMAGE_STD


VIEW_NAMES = ("center", "flip", "left", "right", "up", "down")
_CROP_SIZE = 224
# The directions describe the crop window's movement on the resized original.
_WINDOW_OFFSETS = ((0, 0), (-8, 0), (8, 0), (0, -8), (0, 8))


def normalize_views(views):
    """Convert raw uint8 [..., 3, H, W] to the reference Full CLIP input."""
    if views.dtype != torch.uint8:
        raise TypeError("Expected unnormalized uint8 Full views")
    return TF.normalize(views.to(torch.float32).div_(255), CLIP_IMAGE_MEAN, CLIP_IMAGE_STD)


def _fully_visible(bbox, original_size, resized_size, windows):
    """Require the clipped continuous xyxy person box inside each crop window."""
    try:
        box = np.asarray(bbox, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return False
    if box.size != 4 or not np.isfinite(box).all():
        return False

    width, height = original_size
    rw, rh = resized_size
    x0, y0, x1, y1 = np.clip(box, 0, (width, height, width, height))
    if x0 >= x1 or y0 >= y1:
        return False
    # Compare x' = x * rw / width (and y' analogously) without rounding.
    return all(
        left * width <= x0 * rw and x1 * rw <= (left + _CROP_SIZE) * width
        and top * height <= y0 * rh and y1 * rh <= (top + _CROP_SIZE) * height
        for left, top in windows
    )


def build_validation_views(image, bbox, *, uint8=False):
    """Return (views in VIEW_NAMES order, common visibility of this person)."""
    resized = TF.resize(image, 256, interpolation=InterpolationMode.BICUBIC)
    rw, rh = resized.size
    # torchvision CenterCrop uses round (nearest even), including for odd sizes.
    left = int(round((rw - _CROP_SIZE) / 2))
    top = int(round((rh - _CROP_SIZE) / 2))
    windows = [(left + dx, top + dy) for dx, dy in _WINDOW_OFFSETS]
    crops = [
        TF.pil_to_tensor(TF.crop(resized, y, x, _CROP_SIZE, _CROP_SIZE))
        for x, y in windows
    ]
    crops.insert(1, crops[0].flip((-1,)))
    views = torch.stack(crops)
    eligible = _fully_visible(bbox, image.size, resized.size, windows)
    return (views if uint8 else normalize_views(views)), eligible


class ValidationPerturbations(Dataset):
    """Keep every requested person; expose eligibility as a separate field."""

    def __init__(self, source, indices=None, *, uint8=False):
        if source.train or tuple(source.splits) != ("val",):
            raise ValueError("Expected an EMOTIC Validation-only source")
        self.source = source
        self.indices = range(len(source)) if indices is None else tuple(indices)
        self.uint8 = uint8

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.indices[index]
        with Image.open(self.source.file_paths[row]) as original:
            views, eligible = build_validation_views(
                original.convert("RGB"), self.source.body_bboxes[row], uint8=self.uint8
            )
        target = torch.zeros(len(self.source.classes), dtype=torch.float32)
        target[self.source.targets[row]] = 1
        return {
            "views": views,
            "target": target,
            "sample_id": self.source.sample_ids[row],
            "eligible": eligible,
        }
