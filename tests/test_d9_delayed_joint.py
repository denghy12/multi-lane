import unittest

import torch

from multi_lane.track_a.summary_logit_fusion import joint_fusion_bce


class DelayedJointTest(unittest.TestCase):
    def test_bce_updates_all_views_and_aux_scores_when_available(self):
        scores = torch.tensor([[1., 0., 0.]], requires_grad=True)
        logits = torch.tensor([[[2., 1., -1.]]], requires_grad=True)
        loss, weights = joint_fusion_bce(logits, scores, torch.tensor([True]), torch.tensor([[1.]]))
        loss.backward()
        torch.testing.assert_close(weights, scores.softmax(1))
        self.assertTrue((logits.grad.abs() > 0).all())
        self.assertNotEqual(float(scores.grad[0, 1]), 0.)
        self.assertNotEqual(float(scores.grad[0, 2]), 0.)

    def test_no_gradient_enters_an_unreliable_face(self):
        scores = torch.tensor([[1., 0., 0.]], requires_grad=True)
        logits = torch.tensor([[[2., 1., 4.]]], requires_grad=True)
        loss, weights = joint_fusion_bce(logits, scores, torch.tensor([False]), torch.tensor([[1.]]))
        loss.backward()
        self.assertEqual(float(weights[0, 2]), 0.)
        self.assertEqual(float(logits.grad[0, 0, 2]), 0.)
        self.assertEqual(float(scores.grad[0, 2]), 0.)
        self.assertTrue((logits.grad[0, 0, :2].abs() > 0).all())
        self.assertNotEqual(float(scores.grad[0, 1]), 0.)
