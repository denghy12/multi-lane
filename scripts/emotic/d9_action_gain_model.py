"""Fit an original-image choice over a frozen menu of 17 channel adjustments."""

import numpy as np
import torch
from torch import nn


FEATURES = 3 * 128 + 1
ACTIONS = 17
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.01
OBJECTIVES = ('gain_mse', 'expected_bce')


def _matrix(values, width):
    data = torch.as_tensor(values, dtype=torch.float64, device='cpu')
    if data.ndim != 2 or data.shape[1] != width or not len(data) or not torch.isfinite(data).all():
        raise ValueError(f'Expected a nonempty finite matrix with {width} columns')
    return data


class ActionSelector(nn.Module):
    def __init__(self, objective):
        super().__init__()
        if objective not in OBJECTIVES:
            raise ValueError(f'Unknown selector objective {objective}')
        self.objective = objective
        self.network = nn.Sequential(nn.Linear(FEATURES, 16, dtype=torch.float64), nn.GELU(),
                                     nn.Linear(16, ACTIONS - 1, dtype=torch.float64))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.register_buffer('mean', torch.zeros(ACTIONS - 1, dtype=torch.float64))
        self.register_buffer('scale', torch.ones_like(self.mean))
        self.register_buffer('temperature', torch.tensor(1., dtype=torch.float64))

    def score_outputs(self, raw):
        # Both objectives use the same action-specific units and start from TRAIN means.
        relative = self.mean + self.scale * raw
        return torch.cat((relative.new_zeros((len(relative), 1)), relative), dim=1)

    def forward(self, x):
        return self.score_outputs(self.network(x))


def restore_selector(state, objective):
    with torch.random.fork_rng(devices=[]):
        model = ActionSelector(objective)
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def predict_scores(model, x):
    """Requires only the three CLS summaries and the reliable-Face fraction."""
    scores = model(_matrix(x, FEATURES)).numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite predicted action scores')
    return scores


def choose_actions(scores):
    """Ties with fixed select fixed; ties between positive actions follow the frozen menu order."""
    values = np.asarray(scores)
    if (values.ndim != 2 or values.shape[1] != ACTIONS or not np.isfinite(values).all()
            or np.any(values[:, 0] != 0)):
        raise ValueError('Expected 17 finite action scores with zero in the fixed column')
    return np.argmax(values, axis=1)


def fit_selector(x, gains, *, objective='gain_mse', steps=100, seed=1):
    """Each row is one original, and gains are fixed BCE minus each candidate BCE."""
    x = _matrix(x, FEATURES)
    gains = _matrix(gains, ACTIONS)
    if len(gains) != len(x) or (gains[:, 0] != 0).any() or steps < 1:
        raise ValueError('Expected aligned original-image rows, a zero fixed target, and positive steps')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = ActionSelector(objective)
    targets = gains[:, 1:]
    model.mean.copy_(targets.mean(0))
    model.scale.copy_(targets.std(0, unbiased=False))
    # A training-constant action has no variation for the network to estimate.
    model.scale.masked_fill_(model.scale < 1e-12, 0.)
    divisor = torch.where(model.scale > 0, model.scale, torch.ones_like(model.scale))
    standardized = (targets - model.mean) / divisor
    model.temperature.copy_(targets.square().mean().sqrt().clamp_min(1e-12))
    # The fixed menu is keep, eight Person actions, then eight Face actions.
    unavailable = (x[:, -1:] == 0) & (torch.arange(ACTIONS)[None, :] >= 9)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    trace = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        raw = model.network(x)
        if objective == 'gain_mse':
            loss = (raw - standardized).square().mean()
        else:
            # Minimizing expected candidate BCE is equivalent to maximizing expected gain.
            # A single scale keeps relative gains of different actions and images intact.
            preferences = model.score_outputs(raw) / model.temperature
            probabilities = preferences.masked_fill(unavailable, -torch.inf).softmax(dim=1)
            loss = -(probabilities * (gains / model.temperature)).sum(1).mean()
        if not torch.isfinite(loss):
            raise ValueError('Non-finite selector loss')
        loss.backward()
        optimizer.step()
        trace.append(float(loss.detach()))
    model.eval()
    return model, dict(objective=objective, images=len(x), steps=steps, seed=seed,
                       learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
                       trainable_parameters=sum(p.numel() for p in model.parameters()),
                       temperature=float(model.temperature), loss_trace=trace)
