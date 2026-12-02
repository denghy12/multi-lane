"""Train a zero-start CLS readout with optional joint updates to an anchored gate."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from scripts.emotic.d9_cls_anchored_gate_model import OFFSET_CAP, PENALTY as GATE_PENALTY


CLS_DIM = 512
N_LABELS = 5
HIDDEN_DIM = 16
STEPS = 100
SMOKE_STEPS = 10
HEAD_LEARNING_RATE = 0.001
GATE_LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.01
HEAD_PENALTY = 0.01
SEED = 1


class ResidualMLP(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        weight = torch.as_tensor(weight, dtype=torch.float64, device='cpu').detach().clone()
        bias = torch.as_tensor(bias, dtype=torch.float64, device='cpu').detach().clone()
        if (weight.shape != (N_LABELS, CLS_DIM) or bias.shape != (N_LABELS,)
                or not torch.isfinite(weight).all() or not torch.isfinite(bias).all()):
            raise ValueError('Expected a finite native Task 0 classifier')
        self.register_buffer('base_weight', weight)
        self.register_buffer('base_bias', bias)
        self.residual = nn.Sequential(nn.LayerNorm(CLS_DIM, elementwise_affine=False, dtype=torch.float64),
                                      nn.Linear(CLS_DIM, HIDDEN_DIM, dtype=torch.float64), nn.GELU(),
                                      nn.Linear(HIDDEN_DIM, N_LABELS, dtype=torch.float64))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def old_logits(self, features):
        return F.linear(features, self.base_weight, self.base_bias)

    def residual_logits(self, features):
        return self.residual(features)

    def forward(self, features):
        return self.old_logits(features) + self.residual_logits(features)


def fit_readout(stage, gate, joint=False, smoke=False):
    """Fit on labeled TRAIN images, optionally changing existing gate parameters."""
    fitted_gate = deepcopy(gate).cpu().double().eval().requires_grad_(False)
    if joint and fitted_gate.mode != 'image_channel':
        raise ValueError('The joint arm must start from the prior per-image per-channel gate')
    gate_params = ()
    if joint:
        gate_params = (*fitted_gate.network.parameters(), fitted_gate.channel_basis)
        for parameter in gate_params:
            parameter.requires_grad_(True)

    with torch.no_grad():
        prepared = fitted_gate.prepare(stage)
        inputs = fitted_gate._input(prepared)
        n_images = len(prepared.image_means)
        original_weights, original_offsets = fitted_gate._gate(inputs, n_images)
        original_features = fitted_gate.fused_features(prepared, original_weights)

    targets = torch.as_tensor(stage.targets, dtype=torch.float64, device='cpu')
    if (targets.shape != (len(original_features), N_LABELS)
            or not ((targets == 0) | (targets == 1)).all() or not len(targets)):
        raise ValueError('Expected one binary target row per scored person')
    counts = torch.bincount(prepared.score_inverse, minlength=n_images)
    if not (counts > 0).all():
        raise ValueError('Every TRAIN original image must have a scored person')
    person_weights = (counts[prepared.score_inverse].to(torch.float64) * n_images).reciprocal()

    def image_bce(logits):
        terms = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        return (terms.mean(dim=1) * person_weights).sum()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        head = ResidualMLP(fitted_gate.head_weights[0], fitted_gate.head_biases[0])
        with torch.no_grad():
            torch.testing.assert_close(head(original_features), head.old_logits(original_features), rtol=0, atol=0)

        groups = [{'params': tuple(head.parameters()), 'lr': HEAD_LEARNING_RATE}]
        if joint:
            groups.append({'params': gate_params, 'lr': GATE_LEARNING_RATE})
        optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
        history = dict(bce=[], head_penalty=[], gate_penalty=[])
        for step in range(SMOKE_STEPS if smoke else STEPS):
            optimizer.zero_grad(set_to_none=True)
            if joint:
                weights, offsets = fitted_gate._gate(inputs, n_images)
                features = fitted_gate.fused_features(prepared, weights)
            else:
                features, offsets = original_features, original_offsets

            residual = head.residual_logits(features)
            bce = image_bce(head.old_logits(features) + residual)
            head_penalty = HEAD_PENALTY * residual.square().mean()
            gate_penalty = GATE_PENALTY * (offsets / OFFSET_CAP).square().mean() if joint else bce.new_zeros(())
            loss = bce + head_penalty + gate_penalty
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite readout loss at step {step + 1}')
            loss.backward()
            optimizer.step()
            for name, value in zip(history, (bce, head_penalty, gate_penalty)):
                history[name].append(float(value.detach()))

    with torch.no_grad():
        if joint:
            weights, _ = fitted_gate._gate(inputs, n_images)
            features = fitted_gate.fused_features(prepared, weights)
        else:
            features = original_features
        history.update(final_bce=float(image_bce(head(features))),
                       trainable_head_parameters=sum(parameter.numel() for parameter in head.parameters()),
                       trainable_gate_parameters=sum(parameter.numel() for parameter in gate_params))
    return fitted_gate.eval(), head.eval(), history
