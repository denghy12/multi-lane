"""Adapt only the classifier on the already fused native CLS features."""

import torch
from torch import nn
from torch.nn import functional as F


CLS_DIM = 512
N_LABELS = 5
STEPS = 100
SMOKE_STEPS = 10
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.01
RESIDUAL_PENALTY = 0.01
WEIGHT_ROW_FRACTION = 0.10
BIAS_CAP = 0.25
SEED = 1


class ResidualHead(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        weight = torch.as_tensor(weight, dtype=torch.float64, device='cpu').detach().clone()
        bias = torch.as_tensor(bias, dtype=torch.float64, device='cpu').detach().clone()
        if (weight.shape != (N_LABELS, CLS_DIM) or bias.shape != (N_LABELS,)
                or not torch.isfinite(weight).all() or not torch.isfinite(bias).all()):
            raise ValueError('Expected a finite native Full readout with five classifier rows and width 512')
        self.register_buffer('base_weight', weight)
        self.register_buffer('base_bias', bias)
        self.register_buffer('weight_row_caps', WEIGHT_ROW_FRACTION * torch.linalg.vector_norm(weight, dim=1))
        self.delta_weight = nn.Parameter(torch.zeros_like(weight))
        self.delta_bias = nn.Parameter(torch.zeros_like(bias))

    def forward(self, features):
        return F.linear(features, self.base_weight + self.delta_weight, self.base_bias + self.delta_bias)

    def normalized_residual_mean_square(self):
        scales = torch.where(self.weight_row_caps > 0, self.weight_row_caps, 1.)
        weight_rows = (self.delta_weight / scales[:, None]).square().sum(dim=1)
        bias = (self.delta_bias / BIAS_CAP).square()
        return torch.cat((weight_rows, bias)).mean()

    @torch.no_grad()
    def project_residuals(self):
        norms = torch.linalg.vector_norm(self.delta_weight, dim=1)
        denominator = torch.maximum(norms, self.weight_row_caps).clamp_min(torch.finfo(norms.dtype).tiny)
        self.delta_weight.mul_((self.weight_row_caps / denominator)[:, None])
        self.delta_bias.clamp_(min=-BIAS_CAP, max=BIAS_CAP)

    @torch.no_grad()
    def cap_diagnostics(self):
        return dict(weight_row_caps=self.weight_row_caps.tolist(),
                    weight_row_delta_l2=torch.linalg.vector_norm(self.delta_weight, dim=1).tolist(),
                    bias_cap=BIAS_CAP, bias_delta=self.delta_bias.tolist(),
                    normalized_residual_mean_square=float(self.normalized_residual_mean_square()))


def fit_head(features, stage, weights, bias, smoke=False):
    """Fit the head on TRAIN while leaving the supplied fused features fixed."""
    features = torch.as_tensor(features, dtype=torch.float64, device='cpu').detach()
    targets = torch.as_tensor(stage.targets, dtype=torch.float64, device='cpu')
    inverse = torch.as_tensor(stage.inverse, dtype=torch.long, device='cpu')
    n_images = len(stage.image_ids)
    if (features.ndim != 2 or features.shape[1] != CLS_DIM or not len(features)
            or not torch.isfinite(features).all() or targets.shape != (len(features), N_LABELS)
            or not ((targets == 0) | (targets == 1)).all() or inverse.shape != (len(features),)
            or (inverse < 0).any() or (inverse >= n_images).any()):
        raise ValueError('Expected fused CLS and binary targets aligned with scored original-image groups')
    counts = torch.bincount(inverse, minlength=n_images)
    if not (counts > 0).all():
        raise ValueError('Every TRAIN original image must have a scored person')
    person_weights = (counts[inverse].to(torch.float64) * n_images).reciprocal()

    def image_bce(scores):
        terms = F.binary_cross_entropy_with_logits(scores, targets, reduction='none')
        return (terms.mean(dim=1) * person_weights).sum()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = ResidualHead(weights, bias)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        trace = []
        for step in range(SMOKE_STEPS if smoke else STEPS):
            optimizer.zero_grad(set_to_none=True)
            bce = image_bce(model(features))
            loss = bce + RESIDUAL_PENALTY * model.normalized_residual_mean_square()
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite residual head loss at step {step + 1}')
            loss.backward()
            optimizer.step()
            model.project_residuals()
            trace.append(float(bce.detach()))

    with torch.no_grad():
        final_bce = float(image_bce(model(features)))
    return model.eval(), dict(bce=trace, final_bce=final_bce,
                              trainable_parameters=sum(p.numel() for p in model.parameters()),
                              **model.cap_diagnostics())
