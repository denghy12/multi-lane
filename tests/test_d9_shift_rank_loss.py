import unittest

import torch
import torch.nn.functional as F

from scripts.emotic.d9_shift_rank_train import pair_objective


def example(*, center=(2., 0.), shifted=(-1., 1.), labels=(1., 0.),
            owner=(7, 8), direction=(2, 2), eligible=(True, True)):
    # Class 1 is present for both people, and class 2 is absent for both.
    c = torch.tensor([[value, 0., 0.] for value in center], requires_grad=True)
    s = torch.tensor([[value, 0., 0.] for value in shifted], requires_grad=True)
    target = torch.tensor([[value, 1., 0.] for value in labels])
    loss, counts = pair_objective(c, s, target, torch.tensor(owner), torch.tensor(direction),
                                  torch.tensor(eligible))
    return c, s, loss, counts


class ShiftRankLossTest(unittest.TestCase):
    def test_only_shifted_margin_receives_the_correct_gradient(self):
        c, s, loss, counts = example()
        self.assertEqual(counts.tolist(), [1, 1, 1])
        torch.testing.assert_close(loss, F.softplus(torch.tensor(2.)))
        loss.backward()
        slope = torch.sigmoid(torch.tensor(2.))
        expected = torch.zeros_like(s)
        expected[0, 0], expected[1, 0] = -slope, slope
        torch.testing.assert_close(s.grad, expected)
        self.assertTrue(c.grad is None or torch.count_nonzero(c.grad) == 0)

    def test_empty_or_ineligible_pair_leaves_zero_differentiable_loss(self):
        cases = [
            ('same image', dict(owner=(7, 7)), [0, 0, 0]),
            ('different shifts', dict(direction=(1, 2)), [0, 0, 0]),
            ('unavailable positive', dict(eligible=(False, True)), [0, 0, 0]),
            ('unavailable negative', dict(eligible=(True, False)), [0, 0, 0]),
            ('no negative', dict(labels=(1., 1.)), [0, 0, 0]),
            ('no positive', dict(labels=(0., 0.)), [0, 0, 0]),
            ('center tie', dict(center=(1., 1.)), [1, 0, 0]),
            ('already wrong at center', dict(center=(0., 1.)), [1, 0, 0]),
            ('translated tie', dict(shifted=(1., 1.)), [1, 1, 0]),
            ('still correct after translation', dict(shifted=(2., 1.)), [1, 1, 0]),
        ]
        for label, changes, expected_counts in cases:
            with self.subTest(case=label):
                c, s, loss, counts = example(**changes)
                self.assertEqual(counts.tolist(), expected_counts)
                self.assertEqual(loss.item(), 0.)
                loss.backward()
                self.assertTrue(torch.equal(s.grad, torch.zeros_like(s)))
                self.assertTrue(c.grad is None or torch.count_nonzero(c.grad) == 0)

    def test_two_active_pairs_average_their_individual_losses(self):
        # Two same-direction negatives for the first person; the second negative is harder.
        c = torch.tensor([[2., 0., 0.], [1., 0., 0.], [0., 0., 0.]])
        s = torch.tensor([[-1., 0., 0.], [0., 0., 0.], [2., 0., 0.]], requires_grad=True)
        y = torch.tensor([[1., 1., 0.], [0., 1., 0.], [0., 1., 0.]])
        loss, counts = pair_objective(c, s, y, torch.arange(3), torch.ones(3, dtype=torch.long),
                                      torch.ones(3, dtype=torch.bool))
        self.assertEqual(counts.tolist(), [2, 2, 2])
        torch.testing.assert_close(loss, F.softplus(torch.tensor([1., 3.])).mean())
