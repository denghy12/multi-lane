import unittest

import torch
from multi_lane.track_a.d9_relation_fusion import D9RelationFusion
from scripts.emotic.d9_k7_nocvc import check_native, configure, materialize
from scripts.emotic.d9_stack_protocol import SCHEDULES


class Native(torch.nn.Module):
    task_sizes = (2,)
    r1_layer, current_task_id, output_dim = 8, 0, 512
    r1_kind, r1_bank, visual_encoder = 'native', (), None

    def lane_logits(self, image, all_seen):
        return image[:, None, :]


class NoCVCTest(unittest.TestCase):
    def test_inputs_are_independent(self):
        views = ('full', 'person', 'face')
        model = D9RelationFusion({v: Native() for v in views}, 'sample_full')
        check_native(model)
        x = {v: torch.tensor([[i, i + 1.]]) for i, v in enumerate(views)}
        x['evidence_face_reliable'] = torch.tensor([True])
        out = model(x, independent_branches=True, sample_branch_only=True)
        for v in views:
            torch.testing.assert_close(out['branches'][v], x[v])
        model.branches['face'].r1_kind = 'attention'
        with self.assertRaises(ValueError):
            check_native(model)

    def test_recipe(self):
        self.assertEqual(SCHEDULES['b5nocvc'], (5, 3, 3, 3, 3, 3, 3, 3))
        cfg = dict(branches={k: dict(r1_exchange_layer=8) for k in ('full', 'person', 'face')},
                   branches_only=True, precision='bf16')
        configure(cfg)
        self.assertFalse(cfg['cross_view_attention'])
        for v in cfg['branches'].values():
            self.assertEqual(v, dict(r1_exchange_layer=8, r1_kind='native', r1_frozen_mode=None))

    def test_mirror_and_uncached_tail(self):
        raw = torch.arange(24).reshape(3, 1, 2, 4)
        for m in (0, 2, 3):
            x = dict(slot=torch.tensor([2, 1, 0]), flip=torch.tensor([True, False, True]))
            batch, _ = materialize((x, None), torch.cat((raw, raw[:m].flip(-1))), 3)
            expected = torch.stack((raw[2].flip(-1), raw[1], raw[0].flip(-1)))
            torch.testing.assert_close(batch['face'], expected)
