"""Image selection and exactly balanced postponement of person visits."""
from collections import Counter
import hashlib
import random


def ranked(keys, seed):
    def score(key):
        return hashlib.sha256(f'{seed}/{key}'.encode()).digest()
    return sorted(keys, key=score)


class DelayedSchedule:
    def __init__(self, image_keys, previous, task, warm_epochs, seed):
        self.warm = warm_epochs
        keys = set(image_keys)
        fresh = keys - previous
        wanted = max(1, len(keys) // 10)
        if len(fresh) < wanted:
            raise ValueError('Too few trajectory-unseen images to meet the declared quota')
        self.images = ranked(fresh, f'{seed}/{task}/delayed')[:wanted]
        selected = set(self.images)
        self.positions = [i for i,k in enumerate(image_keys) if k in selected]
        others = [i for i,k in enumerate(image_keys) if k not in selected]
        self.maps = {}
        for e in range(1, warm_epochs+1):
            rng = random.Random(f'{seed}/{task}/{e}/replacement')
            partners = rng.sample(others, len(self.positions))
            self.maps[e] = dict(zip(self.positions, partners))
            self.maps[e+warm_epochs] = dict(zip(partners, self.positions))

    def counts(self, epoch, n):
        mapping = self.maps.get(epoch, {})
        return Counter(mapping.get(i,i) for i in range(n))
