"""Independent current-recipe triplets and a per-arm training-only pixel cache."""
from collections import Counter

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, default_collate
from torchvision import transforms

from scripts.emotic.d9_tenfold_prefetch import PrefetchedLoader


def configure(config):
    if set(config['branches']) != {'full', 'person', 'face'} or not config['branches_only']:
        raise ValueError('Expected a three-view branch-only run')
    for view in config['branches'].values():
        view.update(r1_kind='native', r1_frozen_mode=None)
    config['cross_view_attention'] = False


def check_native(model):
    if set(model.branches) != {'full', 'person', 'face'} or any(
            branch.r1_kind != 'native' or len(branch.r1_bank) for branch in model.branches.values()):
        raise ValueError('All three views must be native, with no cross-view block')


class LocalCrops(Dataset):
    def __init__(self, source, rows):
        self.s, self.rows = source, rows
        ops = source.transforms_by_view['person'][0].transforms
        if not isinstance(ops[1], transforms.Resize) or not isinstance(ops[2], transforms.RandomHorizontalFlip):
            raise ValueError('Unexpected Person crop transform')
        self.resize = transforms.Compose(ops[:2])
        face = source.transforms_by_view['face'][0].transforms
        if not isinstance(face[2], transforms.RandomHorizontalFlip) or face[2].p != .5:
            raise ValueError('Unexpected Face crop transform')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        s, j = self.s, self.rows[index]
        with Image.open(s.file_paths[j]) as image:
            rgb = image.convert('RGB')
        person = self.resize(s._crop_person(rgb, s.body_bboxes[j]))
        face = s.transforms_by_view['face'][1](s._crop_face(rgb, j))
        return np.array(person), face


class Augmented(Dataset):
    """Restore exactly the Full, Person, Face worker draw order. No GPU tensors in workers."""
    def __init__(self, source, rows, pixels):
        self.s, self.pixels = source, pixels
        self.slots = {j: i for i, j in enumerate(rows)}
        self.person = transforms.Compose(source.transforms_by_view['person'][0].transforms[2:])

    def __len__(self):
        return len(self.s)

    def __getitem__(self, j):
        s, slot = self.s, self.slots[j]
        with Image.open(s.file_paths[j]) as image:
            full = s.transforms_by_view['full'][0](image.convert('RGB'))
        person = self.person(Image.fromarray(self.pixels[slot]))
        flip = bool(torch.rand(1) < .5)
        y = torch.zeros(len(s.classes), dtype=torch.long)
        y[s.targets[j]] = 1
        return dict(full=full, person=person, slot=slot, flip=flip,
                    face_training_valid=bool(s.face_training_valid[j]),
                    evidence_face_reliable=bool(s.face_reliable[j])), y


def materialize(batch, bank, n):
    x, y = batch
    idx, flip = x.pop('slot'), x.pop('flip')
    # Frequent people also have their exact mirrored crop cached.
    mirrored = idx < len(bank) - n
    faces = bank[torch.where(mirrored & flip, idx + n, idx)]
    x['face'] = torch.where((~mirrored & flip)[:, None, None, None], faces.flip(-1), faces)
    return x, y


def cached_inputs(source, populations, depth, workers):
    counts = Counter(int(j) for rows, _ in populations for j in rows)
    rows = sorted(counts, key=counts.get, reverse=True)
    n = len(rows)
    pixels = np.empty((n, 224, 224, 3), dtype=np.uint8)
    # Reserve working space and queued batches. On retry keep only the base bank.
    capacity = max(n, (17200-depth*74)*2**20//(3*224*224*4))
    mirror = min(n, capacity-n) if depth > 3 else 0
    bank = torch.empty((n+mirror, 3, 224, 224), device='cuda', dtype=torch.float32)
    loader = DataLoader(LocalCrops(source, rows), batch_size=32, num_workers=workers,
                        generator=torch.Generator().manual_seed(1), pin_memory=True,
                        **({'prefetch_factor': 1} if workers else {}))
    start = 0
    for person, face in loader:
        end = start + len(face)
        pixels[start:end] = person.numpy()
        bank[start:end].copy_(face, non_blocking=True)
        if start < mirror:
            stop = min(end, mirror)
            bank[n+start:n+stop].copy_(bank[start:stop].flip(-1))
        start = end
    if start != n:
        raise RuntimeError('Incomplete training cache')
    data = Augmented(source, rows, pixels)
    with torch.random.fork_rng(devices=[]):
        for i in np.linspace(0, n-1, min(n, 16), dtype=int):
            j = rows[i]
            state = torch.get_rng_state()
            original, label = source[j]
            after = torch.get_rng_state()
            torch.set_rng_state(state)
            x, y = default_collate([data[j]])
            x, y = materialize(({k: t.cuda() for k, t in x.items()}, y), bank, n)
            for k, value in x.items():
                torch.testing.assert_close(value[0].cpu(), original[k], rtol=0, atol=0)
            torch.testing.assert_close(y[0], label, rtol=0, atol=0)
            if not torch.equal(torch.get_rng_state(), after):
                raise RuntimeError('Worker RNG drift')
    print(f'Verified pixels, masks, labels and RNG. Native triplet, {n} training rows, '
          f'{mirror} mirrors, {bank.numel()*4/2**20:.0f} MiB face cache, prefetch {depth}', flush=True)

    def batches(*a, **kw):
        for batch in PrefetchedLoader(DataLoader(*a, **kw), depth):
            yield materialize(batch, bank, n)
    return data, batches
