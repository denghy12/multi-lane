import unittest
from types import SimpleNamespace
import numpy as np
from scripts.bold.tune_capture import missing
from scripts.bold.capture import source
from multi_lane.track_a.runner import task_indices


class TestTune(unittest.TestCase):
    def test_keep_whole_images(self):
        data = SimpleNamespace(images=['a','a','b','c','d','d'], folds=[1,1,1,2,1,1])
        self.assertEqual(missing(data, 1, ['a']), [2, 4, 5])

    def test_complete_train_by_movie(self):
        data = source("train")
        self.assertEqual(len(set(data.movies)), 105)
        for t in range(8):
            scores, _ = data.people(t)
            known = {data.images[i] for i in scores}
            rest = [i for f in range(7) for i in missing(data, f, known)]
            self.assertEqual(sorted(rest), [i for i, key in enumerate(data.images) if key not in known])
            self.assertFalse(any(set(task_indices(t)).intersection(data.targets[i]) for i in rest))
        for movie in set(data.movies):
            self.assertEqual(1,len({data.folds[i] for i,k in enumerate(data.movies) if k == movie}))
