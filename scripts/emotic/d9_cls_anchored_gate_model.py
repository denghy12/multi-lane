"""Learn bounded view weights while preserving the original CLS classifier."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.emotic.d9_cls_anchor_model import AnchorFusion, CLS_DIM, N_LABELS, N_VIEWS
from scripts.emotic.d9_cls_linear_probe import FOLD_COUNT, SEED, make_folds, metrics


MODES = ('static_channel', 'image_scalar', 'image_channel')
CANDIDATE_STEPS = (20, 50, 100)
SMOKE_CANDIDATE_STEPS = (5, 10, 20)
RANK = 4
PCA_DIM = 32
OFFSET_CAP = 0.25
PENALTY = 0.001
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.01


@dataclass
class Prepared:
    aligned: torch.Tensor
    score_reliable: torch.Tensor
    score_inverse: torch.Tensor
    image_means: torch.Tensor
    face_fraction: torch.Tensor
    reference: torch.Tensor

    def subset(self, keep_images):
        """Keep whole originals and remap the remaining supervised image indices."""
        keep_rows = keep_images[self.score_inverse]
        new_ids = keep_images.long().cumsum(dim=0) - 1
        data = Prepared(self.aligned[keep_rows], self.score_reliable[keep_rows],
                        new_ids[self.score_inverse[keep_rows]], self.image_means[keep_images],
                        self.face_fraction[keep_images], self.reference[keep_rows])
        return data, keep_rows


class AnchorGate(nn.Module):
    def __init__(self, mode, weights, biases):
        super().__init__()
        if mode not in ('fixed', *MODES):
            raise ValueError(f'Unrecognized anchored gate: {mode}')
        self.mode = mode
        anchor = AnchorFusion(weights, biases)
        for name in ('head_weights', 'head_biases', 'full_pseudoinverse', 'mix_weights'):
            self.register_buffer(name, getattr(anchor, name))
        self.register_buffer('log_prior', self.mix_weights[1].log().view(1, N_VIEWS, 1))

        if mode == 'static_channel':
            self.raw_offsets = nn.Parameter(torch.zeros(N_VIEWS - 1, CLS_DIM, dtype=torch.float64))
        elif mode in ('image_scalar', 'image_channel'):
            self.register_buffer('pca_center', torch.zeros(CLS_DIM, dtype=torch.float64))
            self.register_buffer('pca_basis', torch.zeros(CLS_DIM, PCA_DIM, dtype=torch.float64))
            self.rank = RANK if mode == 'image_channel' else 1
            self.network = nn.Sequential(
                nn.Linear(N_VIEWS * PCA_DIM + 1, 16, dtype=torch.float64), nn.GELU(),
                nn.Linear(16, (N_VIEWS - 1) * self.rank, dtype=torch.float64),
            )
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)
            if mode == 'image_channel':
                self.channel_basis = nn.Parameter(torch.empty(N_VIEWS - 1, RANK, CLS_DIM, dtype=torch.float64))
                nn.init.normal_(self.channel_basis, std=RANK ** -0.5)

    @torch.no_grad()
    def prepare(self, stage):
        """Pool the complete roster and retain classifier inputs for scored rows."""
        raw = torch.as_tensor(stage.cls, dtype=torch.float64, device='cpu')
        reliable = torch.as_tensor(stage.roster_reliable, dtype=torch.bool, device='cpu')
        owners = torch.as_tensor(stage.roster_inverse, dtype=torch.long, device='cpu')
        rows = torch.as_tensor(stage.score_rows, dtype=torch.long, device='cpu')
        scored_owners = torch.as_tensor(stage.inverse, dtype=torch.long, device='cpu')
        n_images = len(stage.image_ids)
        if (raw.ndim != 3 or raw.shape[1:] != (N_VIEWS, CLS_DIM) or reliable.shape != (len(raw),)
                or owners.shape != (len(raw),) or rows.ndim != 1 or not len(rows)
                or (owners < 0).any() or (owners >= n_images).any()
                or (rows < 0).any() or (rows >= len(raw)).any() or not torch.equal(owners[rows], scored_owners)):
            raise ValueError('Expected complete CLS roster and aligned scored-person rows')
        active = torch.stack((torch.ones_like(reliable), torch.ones_like(reliable), reliable), dim=1)
        raw = raw.masked_fill(~active.unsqueeze(-1), 0)
        counts = torch.bincount(owners, minlength=n_images).to(raw.dtype)
        if not (counts > 0).all():
            raise ValueError('Every selected original must have a complete roster')
        faces = raw.new_zeros((n_images,)).index_add_(0, owners, reliable.to(raw.dtype))
        image_sums = raw.new_zeros((n_images, N_VIEWS, CLS_DIM)).index_add_(0, owners, raw)
        image_means = image_sums / torch.stack((counts, counts, faces), dim=1).clamp_min(1).unsqueeze(-1)

        scored = raw[rows]
        original = torch.einsum('nvd,vcd->nvc', scored, self.head_weights) + self.head_biases
        shared = F.linear(scored[:, 1:], self.head_weights[0], self.head_biases[0])
        aligned_aux = scored[:, 1:] + (original[:, 1:] - shared) @ self.full_pseudoinverse.T
        aligned = torch.cat((scored[:, :1], aligned_aux), dim=1)
        score_reliable = reliable[rows]
        reference = (self.mix_weights[score_reliable.long()].unsqueeze(-1) * original).sum(dim=1)
        return Prepared(aligned, score_reliable, scored_owners, image_means, faces / counts, reference)

    @torch.no_grad()
    def fit_pca(self, prepared):
        if self.mode in ('image_scalar', 'image_channel'):
            observed = prepared.image_means[prepared.face_fraction > 0, 2]
            pooled = torch.cat((prepared.image_means[:, :2].flatten(0, 1), observed), dim=0)
            center = pooled.mean(dim=0)
            centered = pooled - center
            _, eigenvectors = torch.linalg.eigh(centered.T @ centered)
            basis = eigenvectors[:, -PCA_DIM:].flip(dims=(1,))
            # Canonicalize each component's sign so the same inputs have the same coordinates.
            leading = basis.abs().argmax(dim=0, keepdim=True)
            basis = basis * basis.gather(0, leading).sign()
            self.pca_center.copy_(center)
            self.pca_basis.copy_(basis)

    def _input(self, prepared):
        if self.mode not in ('image_scalar', 'image_channel'):
            return None
        projected = (prepared.image_means - self.pca_center) @ self.pca_basis
        face = projected[:, 2].masked_fill((prepared.face_fraction == 0).unsqueeze(-1), 0)
        return torch.cat((projected[:, :2].flatten(1), face, prepared.face_fraction[:, None]), dim=1)

    def _gate(self, inputs, n_images):
        if self.mode == 'fixed':
            offsets = self.log_prior.new_zeros((1, N_VIEWS - 1, 1))
        elif self.mode == 'static_channel':
            offsets = OFFSET_CAP * self.raw_offsets.tanh().unsqueeze(0)
        else:
            raw = self.network(inputs).reshape(n_images, N_VIEWS - 1, self.rank)
            if self.mode == 'image_channel':
                raw = torch.einsum('nvr,vrd->nvd', raw, self.channel_basis)
            offsets = OFFSET_CAP * raw.tanh()
        zeros = torch.zeros_like(offsets[:, :1])
        logits = self.log_prior + torch.cat((zeros, offsets), dim=1)
        return logits.softmax(dim=1).expand(n_images, N_VIEWS, CLS_DIM), offsets

    def fused_features(self, prepared, gate):
        """Read each scored person's gated CLS before applying the Full head."""
        weights = gate[prepared.score_inverse]
        face = weights[:, 2:].masked_fill(~prepared.score_reliable[:, None, None], 0)
        weights = torch.cat((weights[:, :2], face), dim=1)
        weights = weights / weights.sum(dim=1, keepdim=True)
        return (weights * prepared.aligned).sum(dim=1)

    def _readout(self, prepared, gate):
        fused = self.fused_features(prepared, gate)
        return F.linear(fused, self.head_weights[0], self.head_biases[0])

    def forward_prepared(self, prepared, gate_override=None):
        n_images = len(prepared.image_means)
        if gate_override is None:
            gate, _ = self._gate(self._input(prepared), n_images)
        else:
            if gate_override.shape != (n_images, N_VIEWS, CLS_DIM):
                raise ValueError('Expected same-roster gate overrides in [original, view, channel] order')
            gate = gate_override
        return self._readout(prepared, gate), gate

    def forward(self, stage, gate_override=None):
        return self.forward_prepared(self.prepare(stage), gate_override)

    def reference(self, stage):
        """Mix the three old heads on these exact native CLS rows."""
        return self.prepare(stage).reference


def _fit_path(mode, weights, biases, train, targets, checkpoints, held=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = AnchorGate(mode, weights, biases)
    model.fit_pca(train)
    inputs = model._input(train)
    held_inputs = model._input(held) if held is not None else None
    n_images = len(train.image_means)
    counts = torch.bincount(train.score_inverse, minlength=n_images)
    if not (counts > 0).all():
        raise ValueError('Every TRAIN original in each fold must have a supervised person')
    person_weights = (counts[train.score_inverse].to(torch.float64) * n_images).reciprocal()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scores, trace = {}, []
    for step in range(1, max(checkpoints) + 1):
        optimizer.zero_grad(set_to_none=True)
        gate, offsets = model._gate(inputs, n_images)
        logits = model._readout(train, gate)
        losses = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        bce = (losses.mean(dim=1) * person_weights).sum()
        loss = bce + PENALTY * (offsets / OFFSET_CAP).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite anchored gate loss in {mode} at step {step}')
        loss.backward()
        optimizer.step()
        trace.append(float(bce.detach()))
        if held is not None and step in checkpoints:
            with torch.no_grad():
                held_gate, _ = model._gate(held_inputs, len(held.image_means))
                scores[step] = model._readout(held, held_gate).float().numpy()
    return model.eval(), trace, scores


def fit(mode, stage, weights, biases, smoke=False, folds=None):
    """Choose the step budget by pooled TRAIN fold predictions and refit in full."""
    if mode not in MODES:
        raise ValueError('Only the three learnable anchored gate modes are fitted')
    baseline = AnchorGate('fixed', weights, biases)
    data = baseline.prepare(stage)
    fixed, _ = baseline.forward_prepared(data)
    torch.testing.assert_close(fixed, data.reference, rtol=0, atol=1e-9)
    targets = torch.as_tensor(stage.targets, dtype=torch.float64, device='cpu')
    if targets.shape != (len(data.aligned), N_LABELS) or not ((targets == 0) | (targets == 1)).all():
        raise ValueError('Expected one binary target row per scored person')
    folds = make_folds(stage, smoke=smoke) if folds is None else np.asarray(folds)
    if (folds.shape != (len(data.image_means),) or folds.dtype.kind not in 'iu'
            or not np.array_equal(np.unique(folds), np.arange(FOLD_COUNT))):
        raise ValueError('Expected three nonempty original-image TRAIN folds')
    folds = torch.from_numpy(folds)
    checkpoints = SMOKE_CANDIDATE_STEPS if smoke else CANDIDATE_STEPS
    oof = {step: np.empty(targets.shape, dtype=np.float32) for step in checkpoints}
    for slot in range(FOLD_COUNT):
        train, train_rows = data.subset(folds != slot)
        held, held_rows = data.subset(folds == slot)
        train_targets = targets[train_rows]
        if not smoke and not (train_targets != train_targets[0]).any(dim=0).all():
            raise ValueError(f'TRAIN fold {slot} lacks positives or negatives for at least one label')
        _, _, predictions = _fit_path(mode, weights, biases, train, train_targets, checkpoints, held=held)
        for step in checkpoints:
            oof[step][held_rows.numpy()] = predictions[step]
    quality = {step: metrics(stage, oof[step]) for step in checkpoints}
    selected = max(checkpoints, key=lambda step: (quality[step]['mAP'], -quality[step]['image_bce'], -step))
    model, trace, _ = _fit_path(mode, weights, biases, data, targets, (selected,))
    with torch.no_grad():
        logits, _ = model.forward_prepared(data)
    report = dict(selected_steps=selected, candidates=[dict(steps=step, oof_metrics=quality[step]) for step in checkpoints],
                  oof_metrics=quality[selected], train_metrics=metrics(stage, logits.float().numpy()), bce=trace,
                  trainable_parameters=sum(parameter.numel() for parameter in model.parameters()))
    return model, report, oof[selected]
