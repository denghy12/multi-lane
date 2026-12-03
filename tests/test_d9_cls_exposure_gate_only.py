"""Check the frozen-readout exposure comparison at its fitting and swap entry points."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from scripts.emotic import d9_cls_anchored_gate_eval as anchored
from scripts.emotic.d9_cls_exposure_gate import make_gate
from scripts.emotic.d9_cls_exposure_gate_only_eval import fit_one, shuffle_orders


def cohort():
    rng = torch.Generator().manual_seed(71)
    heads = (torch.randn(3, 5, 512, generator=rng, dtype=torch.float64) * .08,
             torch.randn(3, 5, generator=rng, dtype=torch.float64) * .08)
    counts = np.array([1, 2, 2, 2, 1, 1, 2])
    owners = torch.from_numpy(np.repeat(np.arange(len(counts)), counts))
    face = torch.tensor([True, False, True, False, True, True, False, True, True, False, True])
    rows = torch.tensor([8, 1, 2, 4, 5, 6, 7, 9, 0])
    cls = torch.randn(len(owners), 3, 512, generator=rng, dtype=torch.float64) / 512**.5
    targets = torch.randint(0, 2, (len(rows), 5), generator=rng).double()
    branch = torch.einsum('nvd,vkd->nkv', cls[rows], heads[0]) + heads[1].T
    ids = np.array([f'p{i}' for i in range(len(owners))])
    stage = anchored.Stage(cls, face, owners, rows, targets, face[rows], owners[rows], branch,
                           np.array([f'i{i}' for i in range(len(counts))]), ids[rows.numpy()], ids, counts,
                           dict(split='train', smoke=True, source='equal90'))
    return stage, heads


class GateOnlyComparisonTest(unittest.TestCase):
    def test_fit_updates_gate_keeps_cohort_pca_projection_and_heads(self):
        stage, heads = cohort()
        stage.cls.requires_grad_()
        for tensor in heads:
            tensor.requires_grad_()
        initial = make_gate('full', heads, stage)
        with torch.no_grad():
            initial_logits, initial_weights = initial(stage)
            torch.testing.assert_close(initial_logits, anchored.native_reference(stage, heads),
                                       rtol=0, atol=1e-12)
        fitted, summary, train_means = fit_one(stage, heads, steps=3)
        self.assertEqual(len(summary['train_bce']), 3)
        self.assertAlmostEqual(summary['train_bce'][0], summary['startup']['image_bce'], places=7)
        self.assertIsNone(stage.cls.grad)
        self.assertTrue(all(tensor.grad is None for tensor in heads))
        learned = dict(fitted.named_parameters())
        self.assertEqual(set(learned), {'channel_basis', 'network.0.weight', 'network.0.bias',
                                        'network.2.weight', 'network.2.bias'})
        for name, buffer in fitted.named_buffers():
            self.assertFalse(buffer.requires_grad)
            self.assertIsNone(buffer.grad)
            torch.testing.assert_close(buffer, dict(initial.named_buffers())[name], rtol=0, atol=0)
        with torch.no_grad():
            logits, weights = fitted(stage)
            changed, changed_weights = fitted(replace(stage, targets=1 - stage.targets))
            torch.testing.assert_close(changed, logits, rtol=0, atol=0)
            torch.testing.assert_close(changed_weights, weights, rtol=0, atol=0)
            self.assertGreater((weights - initial_weights).abs().max().item(), 1e-6)
            torch.testing.assert_close(train_means['all_train'], weights.mean(dim=0))
            features = fitted.fused_features(fitted.prepare(stage), weights)
            torch.testing.assert_close(logits, features @ heads[0][0].T + heads[1][0])

    def test_same_pattern_swaps_whole_original_and_leaves_singleton_in_place(self):
        stage, _ = cohort()
        patterns = anchored.face_patterns(stage)
        orders = shuffle_orders(patterns)
        self.assertEqual(orders.shape, (20, len(patterns)))
        np.testing.assert_array_equal(orders, shuffle_orders(patterns))
        mobile = [i for i, pattern in enumerate(patterns) if patterns.count(pattern) > 1]
        singleton = [i for i, pattern in enumerate(patterns) if patterns.count(pattern) == 1]
        self.assertTrue(mobile and singleton)
        for order in orders:
            np.testing.assert_array_equal(np.sort(order), np.arange(len(patterns)))
            self.assertEqual([patterns[i] for i in order], patterns)
            self.assertTrue(np.all(order[mobile] != mobile))
            np.testing.assert_array_equal(order[singleton], singleton)


if __name__ == '__main__':
    unittest.main()
