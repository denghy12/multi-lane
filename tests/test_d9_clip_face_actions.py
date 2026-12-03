from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.emotic import d9_clip_face_actions as actions


class FaceActionTest(unittest.TestCase):
    def test_actions_replay_affine_heads_per_person_with_per_original_mixture(self):
        generator = torch.Generator().manual_seed(74)
        def random(*shape):
            return torch.randn(shape, generator=generator, dtype=torch.float64)
        heads = random(3,5,512), random(3,5)
        cls = random(5,3,512)
        rows = torch.tensor([3, 2, 0, 4])
        owners = torch.tensor([0, 0, 1, 1, 2])
        face = torch.tensor([True, False, False, True, True])
        stage = SimpleNamespace(cls=cls, roster_inverse=owners, score_rows=rows, inverse=owners[rows],
                                roster_reliable=face, reliable=face[rows], targets=torch.zeros(4,5),
                                image_ids=np.array(['i0','i1','i2']), sample_ids=np.array(['p3','p2','p0','p4']))
        result = actions.replay_actions(stage, heads)
        native = torch.stack([cls[rows, view] @ heads[0][view].T + heads[1][view] for view in range(3)], dim=2)
        torch.testing.assert_close(torch.from_numpy(result['probs']), native.sigmoid())
        nonface = .8 * native[..., 0] + .2 * native[..., 1]
        for key, face_weight in [('fixed_logits', .20), ('face_logits', .25)]:
            expected = torch.where(face[rows,None], (1-face_weight)*nonface + face_weight*native[..., 2], nonface)
            torch.testing.assert_close(torch.from_numpy(result[key]), expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(result['fixed_logits'][~face[rows]], result['face_logits'][~face[rows]])
        self.assertEqual(result['inverse'].tolist(), [1,1,0,2])

    def test_new_test_seal_required_before_upstream_access(self):
        with TemporaryDirectory() as directory, patch.object(actions, 'OUT', Path(directory)):
            with self.assertRaisesRegex(ValueError, 'Seal the new validation'):
                actions.read_action_rows('test')


if __name__ == '__main__':
    unittest.main()
