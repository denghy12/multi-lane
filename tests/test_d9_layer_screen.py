import copy
import unittest
from unittest.mock import patch

import torch

from multi_lane.track_a.d9_relation_fusion import D9RelationFusion
from multi_lane.track_a.r1_crossvit import VIEWS
from multi_lane.track_a.r1_crossvit_experiment import model_from_config
from scripts.emotic.d9_layer_screen import SITES, configure, training
from test_track_a_reproduction import FakeVisual


def backbone(_path):
    v = FakeVisual()
    blocks = v.transformer.resblocks
    while len(blocks) < 12:
        blocks.append(copy.deepcopy(blocks[0]))
    return v


class ScreenTest(unittest.TestCase):
    @patch('multi_lane.track_a.r1_crossvit_experiment.load_openai_clip_visual', backbone)
    @patch.object(torch.nn.Module, 'cuda', lambda m: m)
    def test_placements_and_updates(self):
        torch.set_num_threads(1)
        ref = dict(epochs=30, mode='sample_holdout', branches={v: dict(
            num_selectors=3, num_prompts=2, num_prompt_layers=1, normalize='pre-head',
            r1_receiver=v, r1_exchange_layer=8, r1_frozen_cap=.05,
            r1_kind='native' if v == 'full' else 'attention',
            r1_frozen_mode=None if v == 'full' else 'patch') for v in VIEWS})
        original = copy.deepcopy(ref)
        pixels = {v: torch.randn(3, 3, 4, 4) for v in VIEWS}
        pixels.update({'evidence_'+v: pixels[v] for v in VIEWS})
        pixels['evidence_face_reliable'] = torch.tensor([True, False, True])
        for arm, (adapter, sites) in SITES.items():
            with self.subTest(arm=arm):
                cfg = configure(ref, arm)
                models, calls = {}, []
                def hook(_, args, out):
                    calls.append(1)
                for v, b in cfg['branches'].items():
                    torch.manual_seed(1)
                    m = models[v] = model_from_config(b, None)
                    if arm == 'Base' and v == 'full':
                        shared = m.head.weight.detach().clone()
                    self.assertTrue(torch.equal(shared, m.head.weight))
                    if adapter:
                        m.adapter_bank.task_adapters[0][str(adapter-1)].register_forward_hook(hook)
                    else:
                        self.assertIsNone(m.adapter_bank)
                    if sites and v != 'full':
                        self.assertEqual(m.frozen_cross_layers, tuple(x-1 for x in sites))
                        agent = m.cross_agent(0, sites[0]-1)
                        self.assertIs(agent, m.cross_agent(0, sites[-1]-1))
                        self.assertEqual(agent.cap, .05)
                        agent.register_forward_hook(hook)
                    else:
                        self.assertFalse(len(m.r1_bank))
                model = D9RelationFusion(models, cfg['mode'], branches_only=True)
                model.activate_task(0)
                main, aux, opt, _ = training.optimizer_for_task(model, cfg, 0)
                outputs = model(pixels, sample_branch_only=True, independent_branches=True)
                self.assertEqual(len(calls), 2*len(sites) + 3*bool(adapter))
                _, bce, asl = training.losses(outputs, torch.ones(3, 5),
                    pixels['evidence_face_reliable'], 3, 2, list(range(5)))
                torch.autograd.backward(bce, inputs=main, retain_graph=bool(aux))
                if aux:
                    torch.autograd.backward(asl, inputs=aux)
                self.assertEqual(bool(aux), bool(adapter))
                for m in models.values():
                    for p in [*m.r1_parameters(), *m.adapter_optimizer_parameters()]:
                        self.assertIsNotNone(p.grad)
                    self.assertTrue(all(p.grad is None for p in m.visual_encoder.parameters()))
                opt.step()
        self.assertEqual(ref, original)

    def test_checkpoint_is_gradient_equivalent(self):
        from multi_lane.track_a.r1_frozen_cross_view import FrozenR1Receiver
        m = FrozenR1Receiver(backbone(None), (5,), num_selectors=3, num_prompts=2,
             num_prompt_layers=1, r1_view='person', r1_layer=5, frozen_cross_mode='patch',
             adapter_mode='image_token', adapter_layer_indices=(1,), adapter_bottleneck_dim=4)
        m.activate_task(0)
        m.train()
        x = torch.randn(4, 3, 4, 4)
        data = dict(full=x, evidence_full=x*.6, evidence_face=x*.8,
                    evidence_face_reliable=torch.tensor([True, False, True, True]))
        def grad(checkpointing):
            m.checkpoint_visual = checkpointing
            m.zero_grad(set_to_none=True)
            z = m.current_all_logits(data)
            z.sum().backward(inputs=list(m.base_optimizer_parameters()), retain_graph=True)
            z.square().sum().backward(inputs=list(m.adapter_optimizer_parameters()))
            return [z.detach(), *[p.grad.clone() for p in m.parameters() if p.grad is not None]]
        ref, actual = grad(False), grad(True)
        self.assertEqual(len(ref), len(actual))
        for a, b in zip(ref, actual):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
