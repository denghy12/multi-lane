"""Fit a task classifier and image-level fusion on frozen Task CLS tokens."""

import torch
from torch import nn
from torch.nn import functional as F


MODES = ('concat', 'feature_fixed', 'image_scalar', 'static_channel', 'image_channel')
CLS_DIM = 512
FEATURE_DIM = 64
N_VIEWS = 3
N_LABELS = 5
SEED = 1
STEPS = 150
SMOKE_STEPS = 12
LEARNING_RATE = 0.002
WEIGHT_DECAY = 0.01


def fusion_inputs(stage):
    return (torch.as_tensor(stage.cls, dtype=torch.float32),
            torch.as_tensor(stage.roster_reliable, dtype=torch.bool),
            torch.as_tensor(stage.roster_inverse, dtype=torch.long), len(stage.image_ids))


class Fusion(nn.Module):
    def __init__(self, mode, n_labels=N_LABELS):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'Unrecognized CLS fusion mode: {mode}')
        self.mode = mode
        self.projectors = nn.ModuleList(
            nn.Sequential(nn.Linear(CLS_DIM, FEATURE_DIM), nn.LayerNorm(FEATURE_DIM))
            for _ in range(N_VIEWS)
        )
        # Make the last layer's initial weights comparable even in the concat arm.
        classifier = nn.Linear(32, n_labels)
        input_dim = N_VIEWS * FEATURE_DIM if mode == 'concat' else FEATURE_DIM
        self.head = nn.Sequential(nn.Linear(input_dim, 32), nn.GELU(), nn.Dropout(0.2), classifier)
        self.register_buffer('log_prior', torch.tensor([0.64, 0.16, 0.20]).log().view(1, N_VIEWS, 1))
        if mode == 'static_channel':
            self.channel_offsets = nn.Parameter(torch.zeros(N_VIEWS, FEATURE_DIM))
        elif mode in ('image_scalar', 'image_channel'):
            self.gate_width = 1 if mode == 'image_scalar' else FEATURE_DIM
            self.gate = nn.Sequential(
                nn.Linear(N_VIEWS * FEATURE_DIM + 1, 16), nn.GELU(), nn.Linear(16, N_VIEWS * self.gate_width)
            )
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def _image_inputs(self, projected, mask, owners, num_images):
        counts = torch.bincount(owners, minlength=num_images).to(projected.dtype)
        face_counts = counts.new_zeros((num_images,)).index_add_(0, owners, mask.to(counts.dtype))
        totals = projected.new_zeros((num_images, N_VIEWS, FEATURE_DIM)).index_add_(0, owners, projected)
        # Distribute Full/Person evidence over all people. Face is averaged only
        # over the people whose input includes a usable matched face.
        divisors = torch.stack((counts, counts, face_counts), dim=1).clamp_min(1)
        means = totals / divisors.unsqueeze(-1)
        face_fraction = face_counts / counts.clamp_min(1)
        return torch.cat((means.flatten(1), face_fraction[:, None]), dim=1)

    def forward(self, stage, gate_override=None):
        """Return person logits and image weights before each person's Face mask."""
        return self._predict(*fusion_inputs(stage), gate_override)

    def _predict(self, cls, mask, owners, num_images, gate_override):
        face_input = cls[:, 2].masked_fill(~mask[:, None], 0)
        face = self.projectors[2](face_input).masked_fill(~mask[:, None], 0)
        projected = torch.stack((self.projectors[0](cls[:, 0]), self.projectors[1](cls[:, 1]), face), dim=1)
        if self.mode == 'concat':
            if gate_override is not None:
                raise ValueError('Concatenation has no gate to override')
            return self.head(projected.flatten(1)), None

        if gate_override is not None:
            if gate_override.shape != (num_images, N_VIEWS, FEATURE_DIM):
                raise ValueError('Expected one three-view gate per original image and channel')
            base_weights = gate_override
        else:
            logits = self.log_prior
            if self.mode == 'static_channel':
                logits = logits + self.channel_offsets
            elif self.mode in ('image_scalar', 'image_channel'):
                pooled = self._image_inputs(projected, mask, owners, num_images)
                logits = logits + self.gate(pooled).reshape(num_images, N_VIEWS, self.gate_width)
            base_weights = logits.softmax(dim=1).expand(num_images, N_VIEWS, FEATURE_DIM)

        weights = base_weights[owners]
        available = torch.stack((torch.ones_like(mask), torch.ones_like(mask), mask), dim=1)
        weights = weights.masked_fill(~available.unsqueeze(-1), 0)
        total = weights.sum(dim=1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        fused = (projected * (weights / total)).sum(dim=1)
        return self.head(fused), base_weights


def fit(mode, stage, smoke=False):
    """Train using labeled TRAIN rows and weight each supervised image equally."""
    cls, mask, owners, num_images = fusion_inputs(stage)
    score_rows = torch.as_tensor(stage.score_rows, dtype=torch.long)
    inverse = torch.as_tensor(stage.inverse, dtype=torch.long)
    targets = torch.as_tensor(stage.targets, dtype=torch.float32)
    if score_rows.numel() == 0 or not torch.equal(owners[score_rows], inverse):
        raise ValueError('The supervised rows must map to their original-image groups')
    labeled_counts = torch.bincount(inverse, minlength=num_images)
    image_weights = 1.0 / (labeled_counts[inverse] * labeled_counts.count_nonzero()).to(cls.dtype)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = Fusion(mode, n_labels=targets.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        # The gate architecture does not change the head's dropout stream.
        torch.manual_seed(SEED)
        trace = []
        for _ in range(SMOKE_STEPS if smoke else STEPS):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model._predict(cls, mask, owners, num_images, None)
            losses = F.binary_cross_entropy_with_logits(logits[score_rows], targets, reduction='none')
            loss = (losses.mean(dim=1) * image_weights).sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite supervised BCE in {mode}')
            loss.backward()
            optimizer.step()
            trace.append(float(loss.detach()))
    return model.eval(), dict(bce=trace,
                              parameters=sum(p.numel() for p in model.parameters()),
                              trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
