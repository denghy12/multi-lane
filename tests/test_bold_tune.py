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

    def test_grid_and_ties(self):
        from scripts.bold.tune import GRID, DEFAULT, BASE, pick, soften
        self.assertEqual(len(set(GRID)), 26)
        self.assertEqual(GRID[BASE], DEFAULT)
        values = np.zeros((26,4))
        values[0,1:3] = 5.
        self.assertEqual(pick(values), BASE)
        values[1,-1] = 1.
        self.assertEqual(pick(values), 1)
        q = np.array([.2,.5,.8])
        np.testing.assert_array_equal(soften(q, 1.), q)
        np.testing.assert_allclose(soften(q, 2.), [1/3,.5,2/3])

    def test_stage_scores(self):
        import torch
        from scripts.bold.tune import SIZES, evaluate
        from multi_lane.track_a import runner as r
        rng = np.random.default_rng(14)
        labels = rng.random((300,26)) > .91
        scores = rng.random((300,26)).astype(np.float32)
        scores[0] = .5
        for complete in (True, False):
            _, stages = evaluate(scores, labels, complete)
            for t, width in enumerate(SIZES):
                y = labels[:, :width]
                ix = np.ones(len(y), bool) if complete else y.any(1)
                ref = r.compute_metrics(t, torch.tensor(scores[ix, :width]), torch.tensor(y[ix]), .5)
                np.testing.assert_allclose(stages[t], [ref.samples, ref.mAP, ref.cF1, ref.oF1], atol=1e-8, rtol=0)
