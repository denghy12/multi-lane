import unittest

import numpy as np
import torch

from scripts.emotic import d9_pca_width_eval as study


class PCAWidthEvalTests(unittest.TestCase):
    def test_compare_checks_both_history_and_person_order(self):
        common = dict(sample_ids=np.array(['a', 'b']), image_ids=np.array(['x']),
                      inverse=np.array([0, 0]), reliable=np.array([1, 0], bool),
                      labels=np.array([[0], [1]]))
        scores = np.array([[0.4], [-0.3]])
        current = dict(**common, fixed_anchor=scores, pca32=scores)
        old = dict(**common, fixed_anchor=scores, image_channel=scores)
        self.assertEqual(study.compare_history(current, old), {'fixed_anchor': 0, 'pca32': 0})
        with self.assertRaises(AssertionError):
            study.compare_history(current, dict(old, sample_ids=old['sample_ids'][::-1]))
        with self.assertRaises(AssertionError):
            study.compare_history(current, dict(old, image_channel=scores + .01))

    def test_across_image_spread_separates_channels_from_originals(self):
        first = torch.linspace(.15, .7, 512, dtype=torch.float64)
        single = torch.stack([first, 1-first, torch.zeros_like(first)])
        weights = torch.stack([single, single])
        flat = study.summarize_gate(weights)
        self.assertEqual(flat['full']['mean_across_image_sd'], 0)
        weights[1, 0] += .1
        weights[1, 1] -= .1
        changed = study.summarize_gate(weights)
        self.assertAlmostEqual(changed['full']['mean_across_image_sd'], .05)
        self.assertEqual(changed['face']['mean_across_image_sd'], 0)
