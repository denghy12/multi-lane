"""Per-emotion view gain prediction and an image-conditioned, anchored CLS gate."""

import torch
from torch import nn
from torch.nn import functional as F

from scripts.emotic import d9_cls_anchored_gate_model as base
from scripts.emotic.d9_cls_gate_eight_model import make_task_folds


MODES = ('score_only', 'with_clip')
RIDGE = 1.0
ACTION_SIZE = 0.05
STEPS = 100
SMOKE_STEPS = 5


def _actions(branches, reliable):
    """Return fixed logits and logits after raising one available view by five points."""
    priors = branches.new_tensor([[0.80, 0.20, 0.00], [0.64, 0.16, 0.20]])[reliable.long()]
    fixed = (branches * priors[:, None, :]).sum(dim=-1)
    # Raise the selected view, drawing from the other available views proportionally.
    delta = ACTION_SIZE * (branches - fixed.unsqueeze(-1)) / (1 - priors[:, None, :])
    delta = delta.masked_fill(priors[:, None, :] == 0, 0)
    return fixed, fixed.unsqueeze(-1) + delta


def action_gains(branches, reliable, targets):
    """Positive means this particular action reduced this person's class BCE."""
    fixed, action = _actions(branches, reliable)
    targets = torch.as_tensor(targets, dtype=branches.dtype)
    if targets.shape != fixed.shape or not ((targets == 0) | (targets == 1)).all():
        raise ValueError('Expected binary labels aligned to current scored people and head classes')
    sign = 1 - 2 * targets
    return F.softplus(sign * fixed).unsqueeze(-1) - F.softplus(sign.unsqueeze(-1) * action)


def _features(branches, reliable, clip_scores, with_clip):
    person, classes, views = branches.shape
    if views != 3 or reliable.shape != (person,):
        raise ValueError('Expected three native logits per person and class and one Face mask')
    scores = branches.sigmoid()
    mask = torch.ones_like(scores, dtype=torch.bool)
    mask[:, :, 2] = reliable[:, None]
    raw = scores.masked_fill(~mask, 0)
    if with_clip:
        cosine = torch.as_tensor(clip_scores, dtype=branches.dtype)
        if cosine.shape != (person, views, classes):
            raise ValueError('Expected complete-roster CLIP cosines in [person, view, local class] order')
        cosine = cosine.transpose(1, 2).masked_fill(~mask, 0)
        if not torch.isfinite(cosine).all() or (cosine.abs() > 1.00001).any():
            raise ValueError('Invalid cosine on an available view')
        raw = torch.cat((raw, cosine), dim=-1)
    fixed, actions = _actions(branches, reliable)
    change = actions.sigmoid() - fixed.sigmoid().unsqueeze(-1)
    # The same corroborating score can help an upward action and hurt a downward one.
    # Preserve the sign of the physical action, without using labels at inference.
    raw = raw.unsqueeze(2).expand(-1, -1, views, -1)
    availability = reliable[:, None, None, None].expand(person, classes, views, 1)
    return torch.cat((raw, change.unsqueeze(-1) * raw, change.unsqueeze(-1), availability), dim=-1)


class GainPredictor(nn.Module):
    """Independent ridge regressions for each emotion and +5-point view action."""

    def __init__(self, classes, with_clip):
        super().__init__()
        width = (6 if with_clip else 3) * 2 + 2
        shape = (classes, 3, width)
        self.register_buffer('center', torch.zeros(shape, dtype=torch.float64))
        self.register_buffer('scale', torch.ones_like(self.center))
        self.register_buffer('slope', torch.zeros_like(self.center))
        self.register_buffer('intercept', torch.zeros(shape[:2], dtype=torch.float64))

    @torch.no_grad()
    def fit(self, x, y, owners, reliable):
        self.center.zero_()
        self.scale.fill_(1)
        self.slope.zero_()
        self.intercept.zero_()
        for view in range(3):
            valid = reliable if view == 2 else torch.ones_like(reliable)
            if not valid.any():
                continue
            # Each eligible original image contributes total weight one.
            group = owners[valid]
            weight = torch.bincount(group)[group].double().reciprocal()
            total = weight.sum()
            x_view = x[valid, :, view].transpose(0, 1)
            y_view = y[valid, :, view].T
            center = (x_view * weight[None, :, None]).sum(1) / total
            centered = x_view - center[:, None]
            sd = ((centered.square() * weight[None, :, None]).sum(1) / total).sqrt()
            sd = torch.where(sd > 1e-8, sd, torch.ones_like(sd))
            z = centered / sd[:, None]
            intercept = (y_view * weight).sum(1) / total
            transpose = z.transpose(1, 2) * weight[None, None, :]
            gram = transpose @ z
            gram.diagonal(dim1=-2, dim2=-1).add_(RIDGE)
            rhs = transpose @ (y_view - intercept[:, None]).unsqueeze(-1)
            self.center[:, view] = center
            self.scale[:, view] = sd
            self.intercept[:, view] = intercept
            self.slope[:, view] = torch.linalg.solve(gram, rhs).squeeze(-1)
        return self

    def forward(self, x, reliable):
        pred = self.intercept + (((x - self.center) / self.scale) * self.slope).sum(-1)
        pred[:, :, 2] = pred[:, :, 2].masked_fill(~reliable[:, None], 0)
        return pred


def _image_gains(stage, gains):
    owners = stage.roster_inverse
    size = len(stage.image_ids)
    sums = gains.new_zeros((size, gains.shape[1], 3)).index_add_(0, owners, gains)
    return (sums / torch.bincount(owners, minlength=size)[:, None, None]).flatten(1)


class ReliabilityGate(base.AnchorGate):
    def __init__(self, weights, biases, mode):
        if mode not in MODES:
            raise ValueError(f'Unknown gain input {mode}')
        super().__init__('image_channel', weights, biases)
        self.use_clip = mode == 'with_clip'
        classes = self.head_weights.shape[1]
        self.predictor = GainPredictor(classes, self.use_clip)
        self.network[0] = nn.Linear(3 * base.PCA_DIM + 1 + classes * 3, 16, dtype=torch.float64)
        self.register_buffer('gain_center', torch.zeros(classes * 3, dtype=torch.float64))
        self.register_buffer('gain_scale', torch.ones_like(self.gain_center))

    @torch.no_grad()
    def gain_features(self, stage, clip_scores):
        raw = torch.as_tensor(stage.cls, dtype=torch.float64)
        logits = torch.einsum('nvd,vcd->ncv', raw, self.head_weights) + self.head_biases.T
        features = _features(logits, stage.roster_reliable, clip_scores, self.use_clip)
        return logits, features

    def gate_input(self, prepared, image_gains):
        return torch.cat((self._input(prepared), (image_gains - self.gain_center) / self.gain_scale), dim=1)

    @torch.no_grad()
    def evaluate(self, stage, clip_scores):
        prepared = self.prepare(stage)
        branches, features = self.gain_features(stage, clip_scores)
        gains = self.predictor(features, stage.roster_reliable)
        inputs = self.gate_input(prepared, _image_gains(stage, gains))
        gate, _ = self._gate(inputs, len(stage.image_ids))
        return dict(logits=self._readout(prepared, gate), fixed=prepared.reference, gate=gate,
                    gain=gains[stage.score_rows], branches=branches[stage.score_rows])


def crossfit_gains(model, stage, features, actual, folds):
    """For every complete-roster person, exclude their entire original from the ridge fit."""
    folds = torch.as_tensor(folds, dtype=torch.long)
    if (folds.shape != (len(stage.image_ids),)
            or not torch.equal(folds.unique(), torch.arange(base.FOLD_COUNT))):
        raise ValueError('Expected three nonempty whole-original folds')
    scored, owners = stage.score_rows, stage.roster_inverse
    all_gains = torch.empty_like(features[:, :, :, 0])
    for fold in range(base.FOLD_COUNT):
        train = folds[owners[scored]] != fold
        held = folds[owners] == fold
        model.predictor.fit(features[scored[train]], actual[train], owners[scored[train]], stage.reliable[train])
        all_gains[held] = model.predictor(features[held], stage.roster_reliable[held])
    model.predictor.fit(features[scored], actual, owners[scored], stage.reliable)
    return all_gains


def fit_task(stage, weights, biases, task, clip_scores, mode, smoke=False, folds=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(base.SEED)
        model = ReliabilityGate(weights, biases, mode)
    prepared = model.prepare(stage)
    branches, features = model.gain_features(stage, clip_scores)
    y = torch.as_tensor(stage.targets, dtype=torch.float64)
    actual = action_gains(branches[stage.score_rows], stage.reliable, y)
    if folds is None:
        folds = make_task_folds(stage, task, smoke=smoke)
    gains = crossfit_gains(model, stage, features, actual, folds)
    image_gains = _image_gains(stage, gains)
    model.gain_center.copy_(image_gains.mean(0))
    scale = image_gains.std(0, unbiased=False)
    model.gain_scale.copy_(torch.where(scale > 1e-8, scale, torch.ones_like(scale)))
    model.fit_pca(prepared)
    inputs = model.gate_input(prepared, image_gains)
    n_images = len(stage.image_ids)
    counts = torch.bincount(stage.inverse, minlength=n_images)
    person_weights = (counts[stage.inverse].double() * n_images).reciprocal()
    baseline_gate, _ = model._gate(inputs, n_images)
    with torch.no_grad():
        fixed = model._readout(prepared, baseline_gate)
        torch.testing.assert_close(fixed, prepared.reference, atol=1e-9, rtol=0)
        replay, _ = _actions(branches[stage.score_rows], stage.reliable)
        torch.testing.assert_close(fixed, replay, atol=1e-9, rtol=0)
    del baseline_gate
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LEARNING_RATE, weight_decay=base.WEIGHT_DECAY)
    steps = SMOKE_STEPS if smoke else STEPS
    trace = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        gate, offsets = model._gate(inputs, n_images)
        logits = model._readout(prepared, gate)
        per_class = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
        bce = (per_class.mean(1) * person_weights).sum()
        loss = bce + base.PENALTY * (offsets / base.OFFSET_CAP).square().mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite gate objective')
        loss.backward()
        optimizer.step()
        trace.append(float(bce.detach()))
    monitor = dict(steps=steps, ridge=RIDGE, action_size=ACTION_SIZE, bce_trace=trace,
                   fold_images=torch.as_tensor(folds).bincount().tolist())
    oof = dict(gain=gains[stage.score_rows].numpy(), actual_gain=actual.numpy(),
               folds=torch.as_tensor(folds).numpy())
    return model.eval(), monitor, oof
