import unittest
from unittest.mock import patch

import torch

from multi_lane.track_a.model import MultiLaneModel
from multi_lane.track_a.r1_crossvit import R1Receiver
from multi_lane.track_a.r1_crossvit_experiment import model_from_config
from multi_lane.track_a.runner import TASK_SIZES, build_optimizer_groups
from scripts.emotic.run_d9_relation_training import losses
from test_track_a_reproduction import FakeVisual


class ProtectedFixedLossTests(unittest.TestCase):
    def test_no_adapter_full_matches_native_multilane_and_has_no_adapter_optimizer_group(self):
        visual = FakeVisual()
        kwargs = dict(num_selectors=2, num_prompts=2, num_prompt_layers=1, normalize='pre-head')
        config = dict(**kwargs, r1_kind='native', r1_receiver='full', r1_exchange_layer=0)
        with patch('multi_lane.track_a.r1_crossvit_experiment.load_openai_clip_visual', return_value=visual), \
             patch.object(R1Receiver, 'cuda', lambda model: model):
            torch.manual_seed(1)
            full = model_from_config(config, None, adapter_mode='disabled')
        torch.manual_seed(1)
        native = MultiLaneModel(visual, TASK_SIZES, **kwargs)
        for model in (full, native):
            model.activate_task(0)
        images = torch.randn(3, 3, 4, 4)
        torch.testing.assert_close(full.current_logits(images), native.current_logits(images), rtol=0, atol=0)
        self.assertIsNone(full.adapter_bank)
        primary, adapters, groups = build_optimizer_groups(full, 0., adapter_learning_rate=.0004)
        self.assertEqual(adapters, [])
        self.assertEqual({id(p) for p in primary}, {id(p) for group in groups for p in group['params']})

    def test_full_adapter_bce_changes_only_the_full_adapter_gradient(self):
        labels = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
        valid = torch.tensor([True, True, False])
        branches = torch.randn(3, 3, 4, generator=torch.Generator().manual_seed(5), requires_grad=True)
        adapters = torch.zeros_like(branches, requires_grad=True)
        full, person, face = (branches + adapters).unbind()
        outputs = dict(fused=full[:, [0, 2]], all_columns=dict(full=full, person=person, face=face))
        args = (outputs, labels, valid, 3, 2, [0, 2])
        old_fused, old_primary, old_adapter = losses(*args, protect_branches=True)
        new_fused, new_primary, new_adapter = losses(*args, protect_branches=True, full_adapter_loss='bce')
        self.assertFalse(new_fused.requires_grad)

        def routed_gradients(fused, primary, adapter):
            primary_grad = torch.autograd.grad(primary + fused, branches, retain_graph=True)[0]
            adapter_grad = torch.autograd.grad(adapter + fused, adapters, retain_graph=True)[0]
            return primary_grad, adapter_grad

        old_primary_grad, old_adapter_grad = routed_gradients(old_fused, old_primary, old_adapter)
        new_primary_grad, new_adapter_grad = routed_gradients(new_fused, new_primary, new_adapter)
        no_full_adapter = losses(*args, protect_branches=True, full_adapter_loss='none')
        native_primary_grad, native_adapter_grad = routed_gradients(*no_full_adapter)
        torch.testing.assert_close(native_primary_grad, old_primary_grad, rtol=0, atol=0)
        self.assertEqual(native_adapter_grad[0].count_nonzero().item(), 0)
        torch.testing.assert_close(native_adapter_grad[1:], old_adapter_grad[1:], rtol=0, atol=0)
        torch.testing.assert_close(new_primary_grad, old_primary_grad, rtol=0, atol=0)
        torch.testing.assert_close(new_adapter_grad[0], old_primary_grad[0], rtol=0, atol=0)
        torch.testing.assert_close(new_adapter_grad[1:], old_adapter_grad[1:], rtol=0, atol=0)
        self.assertFalse(torch.equal(new_adapter_grad[0], old_adapter_grad[0]))
        self.assertEqual(new_adapter_grad[2, ~valid].count_nonzero().item(), 0)

    def test_only_the_fused_gradient_is_removed_from_both_parameter_groups(self):
        labels = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
        valid = torch.tensor([True, True, False])
        branch_params = torch.randn(3, 3, 2, generator=torch.Generator().manual_seed(11),
                                    requires_grad=True)
        adapter_params = torch.zeros_like(branch_params, requires_grad=True)
        scores = branch_params + adapter_params
        full, person, face = scores.unbind()
        fused = torch.where(valid[:, None], .64 * full + .16 * person + .20 * face,
                            .80 * full + .20 * person)
        outputs = dict(fused=fused, all_columns=dict(full=full, person=person, face=face))
        args = (outputs, labels, valid, 3, 2, [0, 1])
        protected, bce, asl = losses(*args, protect_branches=True)
        joint, joint_bce, joint_asl = losses(*args)
        self.assertFalse(protected.requires_grad)
        self.assertTrue(joint.requires_grad)
        torch.testing.assert_close(torch.stack([protected, bce, asl]), torch.stack([joint, joint_bce, joint_asl]),
                                   rtol=0, atol=0)
        for params, branch_loss in ((branch_params, bce), (adapter_params, asl)):
            def gradient(loss):
                return torch.autograd.grad(loss, params, retain_graph=True)[0]
            expected = gradient(branch_loss)
            torch.testing.assert_close(gradient(branch_loss + protected), expected, rtol=0, atol=0)
            self.assertEqual(expected[2, 2].count_nonzero().item(), 0)
            joint_grad = gradient(branch_loss + joint)
            for view in range(3):
                self.assertGreater(expected[view].abs().sum().item(), 0.)
                self.assertFalse(torch.equal(joint_grad[view], expected[view]))


if __name__ == '__main__':
    unittest.main()
