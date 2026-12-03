from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from scripts.emotic import d9_viewclip_model as model


class ViewClipGainTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(41)
        self.weights = torch.randn(3, 3, 512, generator=rng, dtype=torch.float64) * .1
        self.bias = torch.randn(3, 3, generator=rng, dtype=torch.float64) * .1
        owners = torch.arange(12).repeat_interleave(2)
        rows = torch.tensor([i for i in range(24) if i % 4 != 3])
        reliable = (torch.arange(24) % 3) != 0
        self.stage = SimpleNamespace(
            cls=torch.randn(24, 3, 512, generator=rng, dtype=torch.float64),
            image_ids=np.arange(12), roster_reliable=reliable, roster_inverse=owners,
            score_rows=rows, inverse=owners[rows], reliable=reliable[rows],
            targets=torch.randint(2, (len(rows), 3), generator=rng).double())
        self.clip = torch.rand(24, 3, 3, generator=rng)
        self.folds = np.tile(np.arange(3), 4)

    def test_physical_actions_missing_face_and_exact_bce(self):
        branches = torch.tensor([[[1., -2., 4.]], [[3., 1., -2.]]], dtype=torch.float64)
        reliable = torch.tensor([True, False])
        targets = torch.tensor([[1.], [0.]])
        fixed, actions = model._actions(branches, reliable)
        expected = torch.tensor([[.6, .15, .25], [.8, .2, 0]], dtype=torch.float64)
        torch.testing.assert_close(actions[:, :, 2], (branches * expected[:, None, :]).sum(-1))
        torch.testing.assert_close(actions[1, 0, :], torch.tensor([2.7, 2.5, 2.6], dtype=torch.float64))
        gain = model.action_gains(branches, reliable, targets)
        for view in range(3):
            base = F.binary_cross_entropy_with_logits(fixed, targets.double(), reduction='none')
            action = F.binary_cross_entropy_with_logits(actions[:, :, view], targets.double(), reduction='none')
            torch.testing.assert_close(gain[:, :, view], base - action)
        self.assertEqual(gain[1, 0, 2], 0.)

    def test_oof_excludes_every_scored_person_on_held_originals(self):
        gate = model.ReliabilityGate(self.weights, self.bias, 'with_clip')
        stage = self.stage
        branches, features = gate.gain_features(stage, self.clip)
        actual = model.action_gains(branches[stage.score_rows], stage.reliable, stage.targets)
        orig = model.crossfit_gains(gate, stage, features, actual, self.folds)
        held = torch.from_numpy(self.folds == 0)
        perturbed = actual.clone()
        perturbed[held[stage.inverse]] += 100
        changed = model.crossfit_gains(gate, stage, features, perturbed, self.folds)
        torch.testing.assert_close(orig[held[stage.roster_inverse]], changed[held[stage.roster_inverse]],
                                   atol=0, rtol=0)
        self.assertGreater(float((orig[~held[stage.roster_inverse]] - changed[~held[stage.roster_inverse]]).abs().max()), .1)

    def test_predictions_ignore_labels_and_unavailable_face(self):
        stage = self.stage
        gate, history, oof = model.fit_task(stage, self.weights, self.bias, 1, self.clip, 'with_clip',
                                             smoke=True, folds=self.folds)
        self.assertEqual(history['steps'], model.SMOKE_STEPS)
        self.assertEqual(oof['gain'].shape, (len(stage.score_rows), 3, 3))
        result = gate.evaluate(stage, self.clip)
        changed = SimpleNamespace(**vars(stage))
        changed.targets = None
        changed.cls = stage.cls.clone()
        changed.cls[~stage.roster_reliable, 2] += 100
        clip = self.clip.clone()
        clip[~stage.roster_reliable, 2] = float('nan')
        repeat = gate.evaluate(changed, clip)
        for key in ('logits', 'gate', 'fixed', 'gain'):
            torch.testing.assert_close(result[key], repeat[key], atol=1e-14, rtol=0)
        self.assertTrue(torch.all(result['gain'][~stage.reliable, :, 2] == 0))
        torch.testing.assert_close(result['gate'].sum(1), torch.ones_like(result['gate'][:, 0]))

    def test_score_only_ignores_clip_and_uses_same_gate_width(self):
        plain = model.ReliabilityGate(self.weights, self.bias, 'score_only')
        aug = model.ReliabilityGate(self.weights, self.bias, 'with_clip')
        self.assertEqual(plain.network[0].in_features, aug.network[0].in_features)
        _, x = plain.gain_features(self.stage, None)
        _, z = plain.gain_features(self.stage, self.clip * 3)
        torch.testing.assert_close(x, z)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
