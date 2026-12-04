"""Compare with the pinned upstream workspace, including its retained backward graph."""
import ast
import copy
import hashlib
import os
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.emotic.d9_cocoer_operator import refine_batch


def reference_from_source(directory, x, maps, q, lr, apply_qp=True):
    from cvxopt import matrix, solvers
    solvers.options['show_progress'] = False
    models = (directory / 'models_sw.py').read_bytes()
    utils = (directory / 'utils.py').read_bytes()
    assert hashlib.sha256(models).hexdigest() == '7b364667cd7b7ff60ab0a37c95487089c1b2a6ad72484fcb278636313d86706c'
    assert hashlib.sha256(utils).hexdigest() == '934026c5f67f5873d96dc3b563f00dfcc05dbea4289926f6cb19c49bf53f7b67'
    src = models.decode()
    scope = dict(torch=torch, nn=nn, F=F, matrix=matrix, qp=solvers.qp, np=np, copy=copy)
    height, classes = maps[0][-1].in_features, q.shape[1]
    # Execute original functions with their native CVXOPT and Torch operations.
    exec(src[src.index('def get_Gh('):src.index('class TextEncoder2(')], scope)
    loss_class = next(n for n in ast.parse(utils).body if getattr(n, 'name', '') == 'DiscreteLoss')
    for n in ast.walk(loss_class):
        if isinstance(n, ast.Constant) and n.value == 26:
            n.value = classes
    exec(compile(ast.Module([loss_class], type_ignores=[]), '<CocoER DiscreteLoss>', 'exec'), scope)
    # Keep the original loop, autograd calls, .data assignments and parameter
    # resets. Only supply new inputs/shapes/device and observe the temporary heads.
    body = src[src.index('        ret_emo_process_all = []', src.index('class model_GWT(')):
               src.index('        # gather the GWT output')]
    body = body.replace('.cuda(device=int(self.args.gpu))', '.cpu()')
    body = body.replace('256*26', f'{height}*{classes}').replace('size_in=256', f'size_in={height}')
    body = body.replace('1*26', str(classes)).replace('size_out=26', f'size_out={classes}')
    body = body.replace('            # zero grad', '''            direction_w.append(grad_final.detach().clone())
            direction_b.append(bias_grad_final.detach().clone())
            updated.append(torch.stack([self.cls_HFE_ctx(x_ctx_f), self.cls_HFE_body(x_body_f), self.cls_HFE_head(x_head_f)]).squeeze(1).detach())
            # zero grad''')
    if not apply_qp:
        # Control: preserve the measured QP but disable its writes to the
        # prediction-layer weights and biases, leaving the first affine step intact.
        body = body.replace('bias_grad_final * inside_lr', '0 * bias_grad_final * inside_lr')
        body = body.replace('                    grad_final * inside_lr', '                    0 * grad_final * inside_lr')
    local_maps = copy.deepcopy(maps).requires_grad_(True)
    obj = SimpleNamespace(cls_HFE_ctx=local_maps[0], cls_HFE_body=local_maps[1], cls_HFE_head=local_maps[2],
                          vocabulary_informed_output=lambda _: (torch.logit(q), None),
                          args=SimpleNamespace(inside_lr=lr), loss_func=scope['DiscreteLoss']('bce', 'dynamic'))
    scope.update(self=obj, x_context=x[:, 0], x_body=x[:, 1], x_head=x[:, 2], images_context=x[:, 0],
                 bs=len(x), ret={}, direction_w=[], direction_b=[], updated=[])
    for i, view in enumerate(('ctx', 'body', 'head')):
        scope[f'cls_HFE_{view}_original'] = copy.deepcopy(dict(local_maps[i].named_parameters()))
    exec(textwrap.dedent(body), scope)
    for old, new in zip(maps.parameters(), local_maps.parameters()):
        torch.testing.assert_close(old, new, atol=0, rtol=0)
    return dict(after=torch.stack([scope[f'x_{v}_feature_refined'] for v in ('ctx','body','head')], 1),
                temporary_logits=torch.stack(scope['updated']), weight_direction=torch.stack(scope['direction_w']),
                bias_direction=torch.stack(scope['direction_b']))


class OperatorTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)
        self.x = torch.randn(4, 3, 6, dtype=torch.float64)
        self.q = torch.tensor([[.12,.67,.91,.08,.17], [.7,.62,.02,.87,.06],
                               [.04,.08,.1,.2,.07], [.9,.85,.95,.97,.83]], dtype=self.x.dtype)
        self.face = torch.ones(4, dtype=torch.bool)
        self.maps = nn.ModuleList(nn.Sequential(nn.GELU(), nn.Linear(6, 7), nn.GELU(), nn.LayerNorm(7),
                                                nn.Linear(7, 5)).double() for _ in range(3))

    def test_reset_and_unavailable_face(self):
        self.face[1] = False
        out = refine_batch(self.x, self.maps, self.q, self.face)
        order = torch.tensor([2, 0, 3, 1])
        rerun = refine_batch(self.x[order], self.maps, self.q[order], self.face[order])
        torch.testing.assert_close(out['after'][order], rerun['after'])
        torch.testing.assert_close(out['after'][1,2], out['before'][1,2], atol=0, rtol=0)
        self.assertEqual(out['diagnostics']['elimination_order'][1,-1], -1)
        masked = self.x.clone()
        masked[1,2] += 100
        other = refine_batch(masked, self.maps, self.q, self.face)
        torch.testing.assert_close(out['after'][1,:2], other['after'][1,:2], atol=0, rtol=0)
        torch.testing.assert_close(out['diagnostics']['weight_direction'][1],
                                   other['diagnostics']['weight_direction'][1], atol=0, rtol=0)
        zero = refine_batch(self.x, self.maps, self.q, self.face, inside_lr=0.)
        torch.testing.assert_close(zero['before'], zero['after'], atol=0, rtol=0)

    @unittest.skipUnless(os.getenv('D9_COCOER_UPSTREAM'), 'Set D9_COCOER_UPSTREAM to bisno/CocoER at dac8fc1')
    def test_exact_published_loop(self):
        for dtype in (torch.float32, torch.float64):
            maps = self.maps.to(dtype)
            x, q = self.x.to(dtype), self.q.to(dtype)
            original = reference_from_source(Path(os.environ['D9_COCOER_UPSTREAM']), x, maps, q, 1.)
            actual = refine_batch(x, maps.requires_grad_(False), q, self.face)
            tolerance = 5e-5 if dtype == torch.float32 else 5e-6
            errors = {}
            for key, value in original.items():
                current = actual[key] if key in actual else actual['diagnostics'][key]
                errors[key] = (current.double()-value.double()).abs().max().item()
                torch.testing.assert_close(current.double(), value.double(), atol=tolerance, rtol=tolerance)
            no_qp = reference_from_source(Path(os.environ['D9_COCOER_UPSTREAM']), x, maps, q, 1., apply_qp=False)
            hidden_diff = float((no_qp['after'] - original['after']).abs().max())
            head_diff = float((no_qp['temporary_logits'] - original['temporary_logits']).abs().max())
            self.assertEqual(hidden_diff, 0.)
            self.assertGreater(head_diff, 1e-4)
            print(f'Pinned CocoER vs port {dtype}: {errors}; disable shared classifier step: '
                  f'hidden max change={hidden_diff}, temporary logits max change={head_diff}', flush=True)


if __name__ == '__main__':
    unittest.main()
