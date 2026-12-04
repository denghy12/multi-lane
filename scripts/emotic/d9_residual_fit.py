"""Fit Task 0 post-projection residuals while preserving the original image actions."""
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.emotic.d9_cls_anchored_gate_model import CLS_DIM, N_VIEWS
from scripts.emotic.d9_oracle_source import candidate_gates


RANK = 4
SEED = 1
STEPS = 30
SMOKE_STEPS = 2
LR = 0.001
WEIGHT_DECAY = 0.01
TEACHER_WEIGHT = 0.5


@dataclass
class Features:
    aligned: torch.Tensor
    weights: torch.Tensor
    baseline: torch.Tensor
    owners: torch.Tensor


def _readout(model, features, weights):
    fused = (weights * features).sum(1)
    return F.linear(fused, model.head_weights[0].detach(), model.head_biases[0].detach())


@torch.no_grad()
def prepare_features(model, block, actions):
    """Take the original image's action before applying any trainable residual."""
    size = len(block['image_ids'])
    actions = torch.as_tensor(actions, device='cpu')
    names, gates = candidate_gates(model)
    np.testing.assert_array_equal(names, block['action_names'])
    if (actions.shape != (size,) or actions.dtype != torch.long
            or (actions < 0).any() or (actions >= len(gates)).any()):
        raise ValueError('Expected one valid integer action for each complete original')
    stage = SimpleNamespace(cls=block['roster_cls'], roster_reliable=block['roster_reliable'],
                            roster_inverse=block['roster_inverse'], score_rows=block['score_rows'],
                            inverse=block['inverse'], image_ids=block['image_ids'])
    part = model.prepare(stage)
    chosen = gates.index_select(0, actions)
    weights = chosen[part.score_inverse].clone()
    weights[~part.score_reliable, 2] = 0.
    weights = weights / weights.sum(1, keepdim=True)
    baseline = _readout(model, part.aligned, weights)
    expected = np.asarray(block['roster_logits'])[block['score_rows'], actions.numpy()[block['inverse']]]
    np.testing.assert_allclose(baseline.numpy(), expected, atol=1e-9, rtol=0)
    torch.testing.assert_close(weights.sum(1), torch.ones_like(weights[:, 0]), atol=1e-12, rtol=0)
    return Features(part.aligned, weights, baseline, part.score_inverse)


class ResidualViews(nn.Module):
    def __init__(self):
        super().__init__()
        self.views = nn.ModuleList(nn.Sequential(
            nn.Linear(CLS_DIM, RANK, bias=False, dtype=torch.float64),
            nn.Linear(RANK, CLS_DIM, bias=False, dtype=torch.float64),
        ) for _ in range(N_VIEWS))
        for view in self.views:
            nn.init.zeros_(view[-1].weight)

    def forward(self, aligned):
        delta = torch.stack([layer(aligned[:, i]) for i, layer in enumerate(self.views)], dim=1)
        return aligned + delta


def new_models():
    """Construct paired residuals. Both start from identical seeded low-rank maps."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        hard = ResidualViews()
    return nn.ModuleDict({'hard': hard, 'soft': deepcopy(hard)})


def _loss(logits, targets, person_weight):
    per_class = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    return (per_class.mean(1) * person_weight).sum()


def fit_models(model, prepared, block, q, smoke=False):
    """Only optimize the residuals; true-label and auxiliary gradients have identical batch scaling."""
    y = torch.as_tensor(block['labels'], dtype=torch.float64, device='cpu')
    q = torch.as_tensor(q, dtype=torch.float64, device='cpu').detach()
    if (y.shape != prepared.baseline.shape or q.shape != y.shape or not ((y == 0) | (y == 1)).all()
            or not torch.isfinite(q).all() or (q < 0).any() or (q > 1).any()):
        raise ValueError('Expected aligned binary labels and finite teacher probabilities for the scored people')
    size = len(block['image_ids'])
    counts = torch.bincount(prepared.owners, minlength=size)
    if len(counts) != size or (counts == 0).any():
        raise ValueError('Every training image must have at least one scored person')
    weights = 1. / (size * counts[prepared.owners].double())
    steps = SMOKE_STEPS if smoke else STEPS
    models = new_models()
    history = {}
    for name, residual in models.items():
        with torch.no_grad():
            initial = _readout(model, residual(prepared.aligned), prepared.weights)
            torch.testing.assert_close(initial, prepared.baseline, rtol=0, atol=0)
        opt = torch.optim.AdamW(residual.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        trace = []
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            z = _readout(model, residual(prepared.aligned), prepared.weights)
            loss = _loss(z, y, weights)
            if name == 'soft':
                loss = (loss + TEACHER_WEIGHT * _loss(z, q, weights)) / (1. + TEACHER_WEIGHT)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite training objective for {name} residual')
            loss.backward()
            opt.step()
            trace.append(float(loss.detach()))
        with torch.no_grad():
            z = _readout(model, residual(prepared.aligned), prepared.weights)
            history[name] = dict(steps=steps, train_objective_trace=trace,
                                 final_true_image_bce=float(_loss(z, y, weights)),
                                 final_teacher_image_bce=float(_loss(z, q, weights)),
                                 zero_start_logit_max_abs=float((initial - prepared.baseline).abs().max()))
    models.requires_grad_(False).eval()
    return models, dict(rank=RANK, seed=SEED, lr=LR, weight_decay=WEIGHT_DECAY,
                        teacher_weight=TEACHER_WEIGHT, optimizer='AdamW', steps=steps,
                        train_images=size, train_people=len(y), precision='float64',
                        parameters_per_arm=sum(p.numel() for p in models['hard'].parameters()), arms=history)


@torch.no_grad()
def predict(model, prepared, models):
    scores = {'baseline': prepared.baseline.numpy()}
    for name, residual in models.items():
        z = _readout(model, residual(prepared.aligned), prepared.weights)
        if not torch.isfinite(z).all():
            raise ValueError(f'Nonfinite {name} residual logits')
        scores[name] = z.numpy()
    return scores
