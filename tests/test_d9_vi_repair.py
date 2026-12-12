"""Regression checks for the V-I teacher and its training-only calibration."""
import unittest

import numpy as np
import torch

from scripts.emotic.d9_vi_repair_teacher import PersonTeacher, projection_loss, temperature


class TeacherTests(unittest.TestCase):
    def test_mask_excludes_missing_face(self):
        torch.manual_seed(7)
        model = PersonTeacher(3)
        x = torch.randn(2, 1537)
        x[:, -1] = torch.tensor([0., 1.])
        other = x.clone()
        other[:, 1024:-1] += 3.
        torch.testing.assert_close(model(x)[0], model(other)[0], rtol=0, atol=0)
        self.assertFalse(torch.allclose(model(x)[1], model(other)[1]))

    def test_alignment_depends_on_labels(self):
        torch.manual_seed(1)
        model = PersonTeacher(3)
        x = torch.randn(5, 1537)
        x[:, -1] = 1
        text = torch.nn.functional.normalize(torch.randn(3, 512))
        y = torch.zeros(5, 3)
        loss = projection_loss(model, x, y, text, True)
        other = projection_loss(model, x, 1-y, text, True)
        self.assertNotAlmostEqual(loss.item(), other.item())
        loss.backward()
        self.assertTrue(torch.isfinite(model.projection.weight.grad).all())

    def test_calibration(self):
        logits = np.array([-9., -7., 6., 10.])
        self.assertEqual(temperature(logits, logits > 0), 1.)
        t = temperature(logits, np.array([1, 0, 1, 0]))
        self.assertGreater(t, 1.)
        self.assertLessEqual(t, 10.)
        np.testing.assert_array_equal(np.argsort(logits), np.argsort(logits/t))
