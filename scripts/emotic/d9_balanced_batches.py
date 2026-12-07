"""Paired EMOTIC minibatches and person-specific augmentation randomness."""

import hashlib
import random

import numpy as np
import torch
from torch.utils.data import Dataset


def batch_label_counts(targets, batches):
    """Count positive people per batch and current-task class."""
    labels = np.asarray(targets)
    return np.stack([labels[rows].sum(axis=0, dtype=np.int64) for rows in batches])


def _fill_missing_label(labels, batches, counts, receiver, label):
    """Swap two people, retaining every previously covered batch/class pair."""
    target_rows = batches[receiver]
    target_labels = labels[target_rows]
    # Any singleton label on an outgoing row needs to be carried by its replacement.
    target_singletons = target_labels & (counts[receiver] == 1)
    donor_batches = np.flatnonzero(counts[:, label] > 1)
    donor_batches = donor_batches[np.argsort(-counts[donor_batches, label], kind='stable')]
    for donor in donor_batches:
        donor_rows = batches[donor]
        for donor_slot in np.flatnonzero(labels[donor_rows, label]):
            donor_row = donor_rows[donor_slot]
            incoming = labels[donor_row]
            donor_singletons = incoming & (counts[donor] == 1)
            keep_target = np.all(~target_singletons | incoming, axis=1)
            keep_donor = np.all(~donor_singletons | target_labels, axis=1)
            possible = np.flatnonzero(keep_target & keep_donor)
            if possible.size:
                target_slot = possible[0]
                outgoing = target_labels[target_slot]
                delta = incoming.astype(np.int64) - outgoing
                counts[receiver] += delta
                counts[donor] -= delta
                donor_rows[donor_slot], target_rows[target_slot] = target_rows[target_slot], donor_row
                return True
    return False


def make_batches(targets, batch_size, seed, mode):
    """Replay shuffled DataLoader order and optionally repair empty-label batches.

    Rows index the supplied task cohort. Swaps preserve capacities and the complete
    multiset of people; a repair strictly increases the number of covered cells.
    """
    targets = np.asarray(targets)
    if targets.ndim != 2 or not all(targets.shape) or not np.isin(targets, [0, 1]).all():
        raise ValueError('targets must be a nonempty binary people-by-label matrix')
    if batch_size <= 0 or mode not in ('random', 'balanced'):
        raise ValueError('Expected a positive batch size and random or balanced mode')
    generator = torch.Generator().manual_seed(seed)
    # The historical DataLoader consumes a worker base seed before RandomSampler.
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    order = torch.randperm(len(targets), generator=generator).tolist()
    batches = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
    if mode == 'random':
        return batches

    labels = targets.astype(bool, copy=False)
    counts = batch_label_counts(labels, batches)
    totals = counts.sum(axis=0)
    rarest_first = np.flatnonzero(totals > 1)
    rarest_first = rarest_first[np.argsort(totals[rarest_first], kind='stable')]
    # A later swap can free up a donor for an earlier label, so retry pending gaps.
    progress = True
    while progress:
        progress = False
        for label in rarest_first:
            for receiver in np.flatnonzero(counts[:, label] == 0):
                if counts[receiver, label] == 0 and _fill_missing_label(labels, batches, counts, receiver, label):
                    progress = True
    return batches


class PairedAugmentations(Dataset):
    """Give each task/epoch/person its own CPU augmentation RNG in both arms."""

    def __init__(self, dataset, sample_ids, seed, task, epoch):
        if len(dataset) != len(sample_ids):
            raise ValueError('One sample ID is required for each dataset row')
        self.dataset = dataset
        self.sample_ids = sample_ids
        self.prefix = f'{seed}/{task}/{epoch}/'.encode()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample_id = str(self.sample_ids[index]).encode()
        digest = hashlib.blake2b(self.prefix + sample_id, digest_size=8).digest()
        aug_seed = int.from_bytes(digest, 'little')
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        with torch.random.fork_rng(devices=[]):
            try:
                torch.default_generator.manual_seed(aug_seed)
                random.seed(aug_seed)
                np.random.seed(aug_seed % 2**32)
                return self.dataset[index]
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
