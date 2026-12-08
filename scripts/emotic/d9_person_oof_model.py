"""Learn one unrestricted 3-by-512 mixture for each scored person."""
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from scripts.emotic.d9_oof_shrink_model import SEED, ShrinkGate
from scripts.emotic.d9_cls_anchored_gate_model import LEARNING_RATE, WEIGHT_DECAY


class PersonGate(ShrinkGate):
    def __init__(self, weights, biases):
        super().__init__(weights, biases, alpha=1.)

    def person_inputs(self, raw_cls, reliable):
        """Use B's PCA and unavailable-Face handling on a single person's three views."""
        if raw_cls.shape != (len(reliable), 3, self.pca_center.numel()):
            raise ValueError('Expected native CLS for each scored person and each of the three views')
        return self._input(SimpleNamespace(image_means=raw_cls.double(), face_fraction=reliable.double()))

    def person_readout(self, prepared, raw_gate):
        if raw_gate.shape != prepared.aligned.shape:
            raise ValueError('Expected one three-view gate for every scored person and channel')
        weights = self.effective(raw_gate, prepared.score_reliable)
        fused = (weights * prepared.aligned).sum(dim=1)
        return F.linear(fused, self.head_weights[0], self.head_biases[0])

    def person_forward(self, stage):
        prepared = self.prepare(stage)
        inputs = self.person_inputs(stage.cls[stage.score_rows], prepared.score_reliable)
        gate, _ = self._gate(inputs, len(inputs))
        return self.person_readout(prepared, gate), gate

    def forward(self, stage, gate_override=None):
        if gate_override is None:
            return self.person_forward(stage)
        return self.person_readout(self.prepare(stage), gate_override), gate_override


def build(weights, biases):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        return PersonGate(weights, biases)


def fit_gate(model, prepared, raw_cls, targets, steps):
    """Use B's image-balanced full-batch BCE with independently routed people."""
    inputs = model.person_inputs(raw_cls, prepared.score_reliable).detach()
    owners = prepared.score_inverse
    counts = torch.bincount(owners, minlength=len(prepared.image_means))
    if (targets.shape != (len(owners), model.head_weights.shape[1])
            or not ((targets == 0) | (targets == 1)).all() or not (counts > 0).all()):
        raise ValueError('Scored-person targets or original-image membership changed')
    targets = targets.double()
    person_weights = (counts[owners].double() * len(counts)).reciprocal()

    def predict():
        raw, _ = model._gate(inputs, len(inputs))
        return model.person_readout(prepared, raw)

    def loss(logits):
        person_losses = F.binary_cross_entropy_with_logits(logits, targets, reduction='none').mean(1)
        return (person_losses * person_weights).sum()

    with torch.no_grad():
        torch.testing.assert_close(predict(), prepared.reference, rtol=0., atol=1e-9)
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    trace = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        bce = loss(predict())
        if not torch.isfinite(bce):
            raise RuntimeError(f'Nonfinite person gate BCE at step {step + 1}')
        bce.backward()
        optimizer.step()
        trace.append(float(bce.detach()))
    model.eval()
    with torch.no_grad():
        final_loss = loss(predict())
    if not torch.isfinite(final_loss):
        raise RuntimeError('Nonfinite final person gate BCE')
    return dict(steps=steps, bce=trace, final_bce=float(final_loss),
                trainable_parameters=sum(p.numel() for p in model.parameters()))
