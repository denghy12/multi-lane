import unittest

import torch
from torch.nn import functional as F
from multi_lane.track_a.d9_stage1_refinement import corrected_branch_logits


class NativeCorrectionTest(unittest.TestCase):
    def test_matches_explicit_bce_step_and_preserves_gradients(self):
        torch.manual_seed(11)
        x = torch.randn(4, 1, 8, requires_grad=True)
        head = torch.nn.Linear(8, 6)
        pseudo = torch.randint(2, (4, 3)).float()
        available = torch.tensor([True, False, True, False])
        native = head(x)
        actual = corrected_branch_logits(head, x, native, 2, pseudo, available)
        loss = F.binary_cross_entropy_with_logits(native[:, 0, 2:5], pseudo, reduction='sum')
        gradient, = torch.autograd.grad(loss, x, create_graph=True)
        explicit = head(x - .001*(x.square().sum(-1, keepdim=True)+1)*gradient*available[:, None, None])
        torch.testing.assert_close(actual, explicit)
        torch.testing.assert_close(actual[~available], native[~available], atol=0, rtol=0)
        for a, b in zip(torch.autograd.grad(actual.sum(), (x, head.weight, head.bias), retain_graph=True),
                        torch.autograd.grad(explicit.sum(), (x, head.weight, head.bias))):
            torch.testing.assert_close(a, b)
