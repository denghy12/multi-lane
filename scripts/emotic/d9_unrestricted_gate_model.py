"""Learn one unrestricted view softmax per original image and CLS channel."""

import torch
from torch import nn
from torch.nn import functional as F

from scripts.emotic.d9_cls_anchored_gate_model import (
    AnchorGate, CLS_DIM, LEARNING_RATE, N_VIEWS, PCA_DIM, SEED, WEIGHT_DECAY,
)


STEPS = 100
SMOKE_STEPS = 5
HIDDEN_DIM = 16


class UnrestrictedGate(AnchorGate):
    def __init__(self, weights, biases):
        # Start with the frozen readout only. Reuse its alignment, input pooling,
        # TRAIN PCA and per-person Face handling, without creating a rank-four gate.
        super().__init__('fixed', weights, biases)
        self.mode = 'image_channel'
        self.mix_weights.copy_(self.mix_weights.new_tensor([[0.5, 0.5, 0.], [1/3, 1/3, 1/3]]))
        self.log_prior.copy_(self.mix_weights[1].log().view(1, N_VIEWS, 1))
        self.register_buffer('pca_center', self.head_weights.new_zeros((CLS_DIM,)))
        self.register_buffer('pca_basis', self.head_weights.new_zeros((CLS_DIM, PCA_DIM)))
        self.network = nn.Sequential(
            nn.Linear(N_VIEWS * PCA_DIM + 1, HIDDEN_DIM, dtype=torch.float64),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, N_VIEWS * CLS_DIM, dtype=torch.float64),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def _gate(self, inputs, n_images):
        logits = self.network(inputs).reshape(n_images, N_VIEWS, CLS_DIM)
        return logits.softmax(dim=1), logits


def build(weights, biases):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        return UnrestrictedGate(weights, biases)


def fit(stage, weights, biases, smoke=False):
    model = build(weights, biases)
    train = model.prepare(stage)
    model.fit_pca(train)
    inputs = model._input(train)
    images = len(inputs)
    targets = torch.as_tensor(stage.targets, dtype=torch.float64, device='cpu')
    if (targets.shape != (len(train.aligned), model.head_weights.shape[1])
            or not ((targets == 0) | (targets == 1)).all()):
        raise ValueError('Expected a binary target for each scored person and current-task class')
    counts = torch.bincount(train.score_inverse, minlength=images)
    if not (counts > 0).all():
        raise ValueError('Every supervised TRAIN original must have a scored person')
    person_weights = (counts[train.score_inverse].double() * images).reciprocal()
    with torch.no_grad():
        initial, _ = model.forward_prepared(train)
        torch.testing.assert_close(initial, train.reference, rtol=0, atol=1e-9)

    optimizer = torch.optim.AdamW(model.network.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps = SMOKE_STEPS if smoke else STEPS
    trace = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        gate, _ = model._gate(inputs, images)
        logits = model._readout(train, gate)
        losses = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        loss = (losses.mean(dim=1) * person_weights).sum()
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite unrestricted gate BCE at step {step + 1}')
        loss.backward()
        optimizer.step()
        trace.append(float(loss.detach()))
    with torch.no_grad():
        final_logits, _ = model.forward_prepared(train)
        final_losses = F.binary_cross_entropy_with_logits(final_logits, targets, reduction='none')
        final_bce = float((final_losses.mean(1) * person_weights).sum())
    if not torch.isfinite(final_logits).all():
        raise RuntimeError('Nonfinite unrestricted gate prediction after training')
    return model.eval(), dict(steps=steps, bce=trace, final_bce=final_bce,
                              trainable_parameters=sum(p.numel() for p in model.parameters()))
