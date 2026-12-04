import importlib.util
import unittest

import numpy as np

from scripts.emotic.d9_cocoer_eight_update import (
    affine_logits, hard_prompt, shuffled_teacher_indices, teacher_class_gain,
)


class AffineCorrectionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(704)
        self.x = rng.normal(size=(8, 3, 6))
        self.face = np.array([True, False] * 4)
        a = rng.random(self.x.shape)
        a[~self.face, 2] = 0.
        self.a = a / a.sum(axis=1, keepdims=True)
        self.w = rng.normal(size=(3, 6))
        self.b = rng.normal(size=3)
        self.q = rng.random(size=(8, 3))
        self.q[0, 0] = .3

    def evaluate(self, **options):
        return affine_logits(self.x, self.a, self.w, self.b, self.q, self.face, **options)

    def test_actual_per_person_affine_layer_step(self):
        off, on = self.evaluate()
        expected = []
        for i, views in enumerate(self.x):
            corrected = []
            for v, h in enumerate(views):
                logits = np.dot(self.w, h) + self.b
                y = self.q[i].astype(np.float32) > np.float32(.3)
                pos = np.float32(1.) / np.log(np.float32(2.2))
                dz = np.where(y, pos, np.float32(.0001)) * (1. / (1. + np.exp(-logits)) - y)
                dh = self.w.T @ dz
                linear = np.eye(len(h)) - .001 * np.outer(dh, h)
                correct = linear @ h - .001 * dh
                corrected.append(h if v == 2 and not self.face[i] else correct)
            expected.append(self.w @ (self.a[i] * corrected).sum(0) + self.b)
        np.testing.assert_allclose(on, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(off, (self.a * self.x).sum(1) @ self.w.T + self.b, atol=1e-13)

    def test_class_gain_controls_loss_before_backprop(self):
        off, on = self.evaluate()
        np.testing.assert_array_equal(self.evaluate(class_gain=np.ones(3))[1], on)
        np.testing.assert_array_equal(self.evaluate(class_gain=np.zeros(3))[1], off)
        np.testing.assert_array_equal(self.evaluate(inside_lr=0.)[1], off)
        # Independent per-class gradient contributions sum in the affine case.
        parts = [self.evaluate(class_gain=g)[1] - off for g in np.eye(3)]
        np.testing.assert_allclose(sum(parts), on - off, atol=1e-12, rtol=0)
        self.x[~self.face, 2] *= 1000
        np.testing.assert_array_equal(self.evaluate()[1], on)

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('cvxopt'),
                         'Requires torch and cvxopt for the source-verified operator')
    def test_previous_cocoer_operator(self):
        from types import SimpleNamespace

        import torch
        from scripts.emotic.d9_cocoer_model import make_maps
        from scripts.emotic.d9_cocoer_operator import refine_batch

        for classes in (1, 3):
            w, b = self.w[:classes], self.b[:classes]
            q = self.q[:, :classes]
            model = SimpleNamespace(head_weights=[torch.from_numpy(w)], head_biases=[torch.from_numpy(b)])
            heads = make_maps(model, 'affine')
            out = refine_batch(self.x, heads, q, self.face, inside_lr=.001)
            _, on = affine_logits(self.x, self.a, w, b, q, self.face)
            expected = (self.a * out['after'].numpy()).sum(1) @ w.T + b
            np.testing.assert_allclose(on, expected, atol=1e-10, rtol=0)


class TeacherTest(unittest.TestCase):
    def test_strict_float32_threshold_matches_published_pseudo_label(self):
        # A double-precision score slightly above .3 still rounds to the cutoff.
        q = np.array([.3, .300000005, np.nextafter(np.float32(.3), np.float32(1.))])
        np.testing.assert_array_equal(hard_prompt(q), [False, False, True])

    def test_paired_originals_and_face_status(self):
        ids = np.array(['a','a','a','b','c','c','a','a','b','b','c','d'])
        face = np.array([True] * 6 + [False] * 6)
        donors = shuffled_teacher_indices(ids, face, 715)
        np.testing.assert_array_equal(np.sort(donors), np.arange(len(ids)))
        np.testing.assert_array_equal(face[donors], face)
        self.assertTrue(np.all(ids[donors] != ids))
        np.testing.assert_array_equal(donors, shuffled_teacher_indices(ids, face, 715))
        with self.assertRaisesRegex(ValueError, 'No cross-original permutation'):
            shuffled_teacher_indices(ids[:4], face[:4])

    def test_gain_constant_unobserved_and_reversed(self):
        y = np.array([[1,1,1,0,1], [1,0,0,0,1], [0,1,0,0,1], [0,0,0,0,1]])
        p = np.array([[.3,.9,.2,.9,.9], [.9,.9,.9,.1,.1], [.3,.9,.9,.2,.2], [.1,.9,.9,.3,.3]])
        np.testing.assert_array_equal(teacher_class_gain(p, y), [.5,0.,0.,0.,0.])


if __name__ == '__main__':
    unittest.main()
