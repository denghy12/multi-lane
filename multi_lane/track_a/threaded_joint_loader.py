"""Parallel pixel operations with the same augmentation draws as a single D9 worker."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from PIL import Image
import torch
from torchvision import transforms as T
from torchvision.transforms import functional as F

from .runner import LabelView, PadToSquare


def _adjust_color(image, func, value):
    return func(image, value)


def _plan(crop, pipeline):
    """Draw parameters in torchvision's original order before dispatching pixel work."""
    steps = []
    for i, tr in enumerate(pipeline.transforms):
        if isinstance(tr, T.RandomResizedCrop):
            if i != 0:
                raise ValueError('Expected random crop before all size-changing operations')
            top, left, height, width = tr.get_params(crop, tr.scale, tr.ratio)
            steps.append(partial(F.resized_crop, top=top, left=left, height=height, width=width,
                                 size=tr.size, interpolation=tr.interpolation, antialias=tr.antialias))
        elif isinstance(tr, T.RandomHorizontalFlip):
            if torch.rand(1) < tr.p:
                steps.append(F.hflip)
        elif isinstance(tr, T.RandomApply):
            if len(tr.transforms) != 1 or not isinstance(tr.transforms[0], T.ColorJitter):
                raise ValueError('Expected only the D9 optional person ColorJitter')
            if tr.p < torch.rand(1):
                continue
            jitter = tr.transforms[0]
            order, *values = jitter.get_params(jitter.brightness, jitter.contrast, jitter.saturation, jitter.hue)
            adjust = (F.adjust_brightness, F.adjust_contrast, F.adjust_saturation, F.adjust_hue)
            for idx in order.tolist():
                if values[idx] is not None:
                    steps.append(partial(_adjust_color, func=adjust[idx], value=values[idx]))
        elif isinstance(tr, (PadToSquare, T.Resize, T.CenterCrop, T.ToTensor, T.Normalize)):
            steps.append(tr)
        else:
            raise ValueError(f'Unrecognized pixel transform: {tr!r}')
    return steps


class ThreadedJointLabelView(LabelView):
    """PyTorch's worker calls __getitems__ once for the next ordered sampler batch."""

    def __init__(self, source, indices, class_indices, threads):
        super().__init__(source, indices, class_indices)
        if threads < 1:
            raise ValueError('Expected a positive transform thread count')
        self.threads = threads
        self.pool = None

    def _crops(self, index):
        source = self.source
        with Image.open(source.file_paths[index]) as img:
            full = img.convert('RGB')
        return full, source._crop_person(full, source.body_bboxes[index]), source._crop_face(full, index)

    def _prepare(self, index, crops):
        source = self.source
        todo = []
        for view, crop in zip(('full', 'person', 'face'), crops):
            own, evidence = source.transforms_by_view[view]
            todo.append((view, crop, _plan(crop, own), evidence))
        return index, todo

    def _apply(self, job):
        index, todo = job
        source = self.source
        data = {}
        for view, crop, plan, evidence in todo:
            image = crop
            for step in plan:
                image = step(image)
            data[view] = image
            data['evidence_' + view] = evidence(crop)
        data['evidence_face_reliable'] = torch.tensor(source.face_reliable[index], dtype=torch.bool)
        data['face_training_valid'] = torch.tensor(source.face_training_valid[index], dtype=torch.bool)
        target = torch.zeros(len(source.classes), dtype=torch.long)
        target[source.targets[index]] = 1
        return data, target[list(self.class_indices)].float()

    def __getitems__(self, indices):
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=self.threads)
        rows = [self.indices[index] for index in indices]
        result = []
        # Bound decoded original-image storage even if the sampler yields large images.
        for start in range(0, len(rows), self.threads * 2):
            group = rows[start:start + self.threads * 2]
            crops = self.pool.map(self._crops, group)
            jobs = [self._prepare(index, record) for index, record in zip(group, crops)]
            result.extend(self.pool.map(self._apply, jobs))
        return result
