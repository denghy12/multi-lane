"""Compare full channel reweighting with reweighting the old head's visible input."""
from dataclasses import dataclass, replace

import torch

from scripts.emotic.d9_cls_anchored_gate_model import AnchorGate, Prepared
from scripts.emotic.d9_cls_joint_readout_model import SEED


@dataclass
class VisiblePrepared(Prepared):
    fixed_remainder: torch.Tensor


class VisibleUpdateGate(AnchorGate):
    @torch.no_grad()
    def prepare(self, stage):
        data = super().prepare(stage)
        # Project each view before gating. Keep all other information at its
        # original fixed mixture, so the MLP sees the same 512D starting point.
        visible = (data.aligned @ self.head_weights[0].T) @ self.full_pseudoinverse.T
        prior = self.mix_weights[1].view(1, 3, 1).expand(len(data.image_means), 3, 512)
        remainder = super().fused_features(replace(data, aligned=data.aligned - visible), prior)
        return VisiblePrepared(**vars(replace(data, aligned=visible)), fixed_remainder=remainder)

    def fused_features(self, prepared, gate):
        return super().fused_features(prepared, gate) + prepared.fixed_remainder


def make_gate(mode, heads, stage=None):
    if mode not in ('fixed', 'full', 'visible'):
        raise ValueError(f'Unknown feature-fusion mode: {mode}')
    gate_class = VisibleUpdateGate if mode == 'visible' else AnchorGate
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        gate = gate_class('fixed' if mode == 'fixed' else 'image_channel', *heads).eval()
    if stage is not None and mode != 'fixed':
        gate.fit_pca(gate.prepare(stage))
    return gate
