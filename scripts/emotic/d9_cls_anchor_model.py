"""Preserve the old Task 0 view readouts before adapting fused CLS features."""

import torch
from torch import nn
from torch.nn import functional as F


RANK = 4
DELTA_CAP = 0.05
STEPS = 100
SMOKE_STEPS = 12
LEARNING_RATE = 0.005
WEIGHT_DECAY = 0.01
SEED = 1
N_VIEWS = 3
N_LABELS = 5
CLS_DIM = 512


def _stage_inputs(stage):
    cls = torch.as_tensor(stage.cls, dtype=torch.float64, device='cpu')
    reliable = torch.as_tensor(stage.roster_reliable, dtype=torch.bool, device='cpu')
    if cls.ndim != 3 or cls.shape[1:] != (N_VIEWS, CLS_DIM) or reliable.shape != (len(cls),):
        raise ValueError('Expected scored person CLS in Full/Person/Face order with aligned Face availability')
    active = torch.stack((torch.ones_like(reliable), torch.ones_like(reliable), reliable), dim=1)
    return cls.masked_fill(~active.unsqueeze(-1), 0.0), reliable


class AnchorFusion(nn.Module):
    def __init__(self, weights, biases):
        super().__init__()
        weights = torch.as_tensor(weights, dtype=torch.float64, device='cpu').detach().clone()
        biases = torch.as_tensor(biases, dtype=torch.float64, device='cpu').detach().clone()
        if (weights.ndim != 3 or weights.shape[0] != N_VIEWS or weights.shape[2] != CLS_DIM
                or not 1 <= weights.shape[1] <= CLS_DIM or biases.shape != weights.shape[:2]
                or not torch.isfinite(weights).all() or not torch.isfinite(biases).all()):
            raise ValueError('Expected finite native affine heads in Full/Person/Face order')

        u, singular_values, vh = torch.linalg.svd(weights[0], full_matrices=False)
        threshold = torch.finfo(weights.dtype).eps * CLS_DIM * singular_values[0]
        if (singular_values <= threshold).any():
            raise ValueError('The native Full classifier must have full row rank for exact CLS anchoring')
        basis = vh.T.contiguous()
        inverse = (basis / singular_values) @ u.T
        self.register_buffer('head_weights', weights)
        self.register_buffer('head_biases', biases)
        self.register_buffer('full_pseudoinverse', inverse)
        self.register_buffer('rowspace_basis', basis)
        self.register_buffer('mix_weights', torch.tensor([[0.80, 0.20, 0.0], [0.64, 0.16, 0.20]],
                                                         dtype=torch.float64))

        self.auxiliary = nn.ModuleList(nn.Sequential(
            nn.Linear(CLS_DIM, RANK, bias=False, dtype=torch.float64),
            nn.Linear(RANK, weights.shape[1], bias=False, dtype=torch.float64),
        ) for _ in range(N_VIEWS - 1))
        for adapter in self.auxiliary:
            nn.init.zeros_(adapter[-1].weight)

    def _original_logits(self, cls):
        return torch.einsum('nvd,vcd->nvc', cls, self.head_weights) + self.head_biases

    def _full_head(self, cls):
        return F.linear(cls, self.head_weights[0], self.head_biases[0])

    def _aux_delta(self, cls):
        coefficients = torch.stack([adapter(cls[:, slot]) for slot, adapter in enumerate(self.auxiliary, 1)], dim=1)
        norm = torch.linalg.vector_norm(coefficients, dim=-1, keepdim=True)
        coefficients = coefficients * (DELTA_CAP / norm.clamp_min(DELTA_CAP))
        # The columns of the basis are orthonormal, so this expansion preserves
        # the clipped L2 norm of the correction in the 512-dimensional feature.
        return coefficients @ self.rowspace_basis.T

    def _features(self, cls, reliable, adapted):
        differences = self._original_logits(cls)[:, 1:] - self._full_head(cls[:, 1:])
        auxiliaries = cls[:, 1:] + differences @ self.full_pseudoinverse.T
        if adapted:
            auxiliaries = auxiliaries + self._aux_delta(cls)
        aligned = torch.cat((cls[:, :1], auxiliaries), dim=1)
        return (self.mix_weights[reliable.long()].unsqueeze(-1) * aligned).sum(dim=1)

    def forward(self, stage, adapted=True):
        cls, reliable = _stage_inputs(stage)
        return self._full_head(self._features(cls, reliable, adapted))

    def reference(self, stage):
        """Mix each original head's scores on these exact CLS rows for the parity check."""
        cls, reliable = _stage_inputs(stage)
        return (self.mix_weights[reliable.long()].unsqueeze(-1) * self._original_logits(cls)).sum(dim=1)

    def delta_norms(self, stage):
        """Return applied per-view correction norms in Person/Face order."""
        cls, _ = _stage_inputs(stage)
        return torch.linalg.vector_norm(self._aux_delta(cls), dim=-1)


def fit(stage, weights, biases, smoke=False):
    """Optimize only the zero-initialized auxiliary corrections on labeled TRAIN."""
    cls, reliable = _stage_inputs(stage)
    targets = torch.as_tensor(stage.targets, dtype=torch.float64, device='cpu')
    inverse = torch.as_tensor(stage.inverse, dtype=torch.long, device='cpu')
    n_images = len(stage.image_ids)
    if (targets.shape != (len(cls), N_LABELS) or inverse.shape != (len(cls),) or not len(cls)
            or not ((targets == 0) | (targets == 1)).all() or (inverse < 0).any() or (inverse >= n_images).any()):
        raise ValueError('Expected one binary target row and image assignment per scored person')
    counts = torch.bincount(inverse, minlength=n_images)
    if not (counts > 0).all():
        raise ValueError('Every TRAIN image must have a scored person')
    person_weights = (counts[inverse] * n_images).to(torch.float64).reciprocal()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = AnchorFusion(weights, biases)
        with torch.no_grad():
            base_features = model._features(cls, reliable, adapted=False)
            torch.testing.assert_close(model._full_head(base_features), model.reference(stage), rtol=0, atol=1e-9)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        mix = model.mix_weights[reliable.long(), 1:].unsqueeze(-1)
        trace = []
        for _ in range(SMOKE_STEPS if smoke else STEPS):
            optimizer.zero_grad(set_to_none=True)
            features = base_features + (mix * model._aux_delta(cls)).sum(dim=1)
            logits = model._full_head(features)
            losses = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
            loss = (losses.mean(dim=1) * person_weights).sum()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite anchored CLS training BCE')
            loss.backward()
            optimizer.step()
            trace.append(float(loss.detach()))
    return model.eval(), dict(bce=trace, trainable_parameters=sum(p.numel() for p in model.parameters()))
