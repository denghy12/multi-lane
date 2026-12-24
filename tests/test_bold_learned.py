import unittest
import torch
import numpy as np
from scripts.bold.learned import (PAIRS,GATES,BASE_GATE,BASE_PAIR,PREVIOUS,
    build, predict, Prepared, trajectory, pure, source, load, corrected, teacher, init, shared_pca)


class TestLearned(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(len(set(PAIRS)),63)
        self.assertEqual(len(set(GATES)),108)
        self.assertIn(BASE_GATE,GATES)
        self.assertIn(BASE_PAIR,PAIRS)
        self.assertIn(PREVIOUS,PAIRS)
        with self.assertRaises(ValueError):
            build(None,alpha=.5)

    def test_masks_and_training(self):
        torch.set_num_threads(1)
        stage,heads = load("formal",6,"fold2","train")
        m = init(heads,shared_pca(build(heads).prepare(stage))[:2],16,8)
        x = corrected(stage,m,heads,teacher(6,"train"),2)
        z = pure(x)
        self.assertIsNone(z.reference)
        before = predict(m,z)
        list(trajectory(m,z,stage.targets.double(),.003,[2]))
        after = predict(m,z)
        self.assertTrue((before!=after).any())
        self.assertTrue((~z.score_reliable).any())
        z.aligned[~z.score_reliable,2] += 10.
        torch.testing.assert_close(predict(m,z),after,rtol=0,atol=0)
        x.reference.fill_(float("nan"))
        torch.testing.assert_close(predict(m,pure(x)),after,rtol=0,atol=0)

    def test_fold_groups(self):
        data=source("train")
        self.assertEqual(len(set(zip(data.movies,data.folds))),105)
        self.assertEqual(len(set(data.movies)),105)
        self.assertEqual(set(data.folds),set(range(7)))
        self.assertEqual(len(data),9222)
