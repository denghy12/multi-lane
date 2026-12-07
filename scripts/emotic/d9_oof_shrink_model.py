"""Gate with Full score fixed at one and post-mask shrinkage for each person."""
import torch

from scripts.emotic.d9_unrestricted_gate_model import (
    SEED, UnrestrictedGate, train_prepared,
)


ARMS = {'A': ('fold_seen', 1.), 'B': ('oof', 1.), 'C': ('fold_seen', .25), 'D': ('oof', .25)}


class ShrinkGate(UnrestrictedGate):
    def __init__(self, weights, biases, alpha):
        super().__init__(weights, biases, variant='full_one')
        if not 0. <= alpha <= 1.:
            raise ValueError('Shrinkage must be in [0, 1]')
        self.alpha = float(alpha)

    def effective(self, raw, reliable):
        """Return the coefficients applied to each scored person's aligned CLS."""
        face = raw[:, 2:].masked_fill(~reliable[:, None, None], 0.)
        masked = torch.cat((raw[:, :2], face), dim=1)
        free = masked / masked.sum(dim=1, keepdim=True)
        fixed = self.mix_weights[reliable.long(), :, None]
        return fixed + self.alpha * (free - fixed)

    def _readout(self, prepared, gate):
        free_logits = super()._readout(prepared, gate)
        if self.alpha == 1.:
            return free_logits
        # The frozen affine classifier commutes with mixing two normalized
        # person-level weights. The reference already uses each person's Face mask.
        return prepared.reference + self.alpha * (free_logits - prepared.reference)


def build(weights, biases, alpha):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        return ShrinkGate(weights, biases, alpha)
