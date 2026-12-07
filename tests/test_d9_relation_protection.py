import unittest

import torch

from scripts.emotic.run_d9_relation_training import losses


class ProtectedFixedLossTests(unittest.TestCase):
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
