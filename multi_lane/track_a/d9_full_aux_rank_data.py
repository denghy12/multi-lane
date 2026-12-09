"""Task 7's original joint-source Full training pixels, with deterministic auxiliary views."""
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from .d9_shift_rank_data import _pair, direction_order
from .fusion_population import image_group
from .r1_crossvit_experiment import single_thread_worker
from .runner import fit_calibration_indices, set_seed, task_indices


class Task7FullAuxPairs(Dataset):
    """Use the original joint source for the supervised Full input on every row."""

    def __init__(self, source, seed=1, indices=None):
        if not source.train or tuple(source.splits) != ('train',) or not hasattr(source, 'transforms_by_view'):
            raise ValueError('Expected the original JointEMOTIC TRAIN source')
        self.source = source
        self.seed = seed
        self.class_indices = task_indices(7)
        roster, _ = fit_calibration_indices(source, self.class_indices, 0.)
        self.indices = tuple(roster if indices is None else indices)
        if indices is not None and (len(set(self.indices)) != len(self.indices)
                                    or not set(self.indices).issubset(roster)):
            raise ValueError('Expected unique source indices from the official Task 7 TRAIN roster')
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.order = direction_order(self.seed, epoch)

    @property
    def preferred_direction(self):
        return self.order[0]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.indices[index]
        # Delegate all original transforms, including Person and Face draws, in their
        # historical order. The next person in this worker must see the same RNG state.
        historical_views, target = self.source[row]
        main = historical_views['full']
        del historical_views

        # The extra decode and the two deterministic crops consume no worker RNG.
        with Image.open(self.source.file_paths[row]) as original:
            auxiliary, direction = _pair(original.convert('RGB'), self.source.body_bboxes[row], self.order)
        person = self.source.sample_ids[row]
        return dict(full=main, views=auxiliary, target=target[list(self.class_indices)].float(),
                    eligible=direction != 'center', sample_id=person, image_id=image_group(person),
                    direction=direction)


def build_historical_loader(data, epoch, batch_size=64, workers=2):
    """Original protected-fixed shuffle, base worker seeds and last partial batch."""
    if epoch < 1:
        raise ValueError('Training epochs start at one')
    seed = data.seed + 7 * 10_000 + epoch
    generator = torch.Generator().manual_seed(seed)
    set_seed(seed, tf32=True)
    data.set_epoch(epoch - 1)
    return DataLoader(data, batch_size=batch_size, shuffle=True, generator=generator,
                      num_workers=workers, pin_memory=True, worker_init_fn=single_thread_worker,
                      **({'prefetch_factor': 1} if workers else {}))
