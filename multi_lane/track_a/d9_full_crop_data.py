"""Full-only TRAIN pixels with the original joint loader's augmentation stream."""
import hashlib

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

from .d9_joint_data import JointEMOTIC
from .paired_transforms import PairedFullPersonTransform


CROP_MODES = ('historical', 'miss_retry', 'random_retry')
RANDOM_RETRY_PROBABILITY = .125
CROP_COUNT_NAMES = ('bbox_valid', 'first_miss', 'replaced', 'replaced_first_miss',
                    'rescued', 'lost', 'final_miss')


def _draw_key(seed, task, epoch, sample_id, purpose):
    value = f'{seed}/{task}/{epoch}/{sample_id}/{purpose}'.encode()
    return int.from_bytes(hashlib.blake2b(value, digest_size=8).digest(), 'big')


def _misses(box, crop):
    if box is None:
        return False
    top, left, height, width = crop
    x1, y1, x2, y2 = box
    return min(x2, left + width) <= max(x1, left) or min(y2, top + height) <= max(y1, top)


def full_training_crop(image, bbox, transform, mode, seed, task, epoch, sample_id):
    cropper, *after_crop = transform.transforms
    if not isinstance(cropper, transforms.RandomResizedCrop):
        raise ValueError('Expected the original Full training RandomResizedCrop')
    first = cropper.get_params(image, cropper.scale, cropper.ratio)
    box = PairedFullPersonTransform.target_box(bbox, *image.size)
    first_miss = _misses(box, first)
    replace = mode == 'miss_retry' and first_miss
    if mode == 'random_retry':
        # Independent uniform hash draw. Never condition the control on annotations or crop quality.
        key = _draw_key(seed, task, epoch, sample_id, 'choose')
        replace = key < int(RANDOM_RETRY_PROBABILITY * 2**64)
    chosen = first
    if replace:
        # torchvision's get_params has no generator argument. Fork the CPU stream in this
        # worker and restore it before the original flip and all subsequent augmentations.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(_draw_key(seed, task, epoch, sample_id, 'crop'))
            chosen = cropper.get_params(image, cropper.scale, cropper.ratio)
    final_miss = _misses(box, chosen)
    pixels = TF.resized_crop(image, *chosen, cropper.size, cropper.interpolation,
                             antialias=cropper.antialias)
    for operation in after_crop:
        pixels = operation(pixels)
    counts = torch.tensor((box is not None, first_miss, replace, replace and first_miss,
                           first_miss and not final_miss, not first_miss and final_miss,
                           final_miss), dtype=torch.long)
    return pixels, counts


class FullCropTrainingSource(JointEMOTIC):
    def __init__(self, inputs, mode, seed):
        if mode not in CROP_MODES:
            raise ValueError(f'Unknown training crop mode {mode}')
        super().__init__(inputs, 'train')
        self.mode = mode
        self.seed = seed

    def set_epoch(self, task, epoch):
        self.task = task
        self.epoch = epoch

    def __getitem__(self, index):
        with Image.open(self.file_paths[index]) as original:
            full = original.convert('RGB')
        bbox = self.body_bboxes[index]
        pixels, counts = full_training_crop(
            full, bbox, self.transforms_by_view['full'][0], self.mode, self.seed,
            self.task, self.epoch, self.sample_ids[index])
        # These TRAIN transforms consume worker RNG before the next Full draw. The three
        # deterministic evidence transforms consume none. Only Full pixels enter training.
        self.transforms_by_view['person'][0](self._crop_person(full, bbox))
        self.transforms_by_view['face'][0](self._crop_face(full, index))
        target = torch.zeros(len(self.classes), dtype=torch.long)
        target[self.targets[index]] = 1
        return {'full': pixels, 'crop_counts': counts}, target


def make_source(inputs, mode, seed):
    return FullCropTrainingSource(inputs, mode, seed)
