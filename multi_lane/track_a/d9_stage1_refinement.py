"""One differentiable native-CLS hard-BCE step before supervised branch readout."""
import torch
from torch.nn import functional as F


def corrected_branch_logits(head, features, native_logits, start, targets, available):
    # Compute the small displacement in FP32. Adding W @ delta to the native
    # logits avoids rounding the step away when the outer forward runs in BF16.
    with torch.autocast(device_type=features.device.type, enabled=False):
        h = features[:, 0].float()
        cols = slice(start, start + targets.shape[1])
        w = head.weight[cols].float()
        p = F.linear(h, w, head.bias[cols].float()).sigmoid()
        delta = .001 * (h.square().sum(-1, keepdim=True) + 1) * ((targets.float() - p) @ w)
        if available is not None:
            delta = delta.masked_fill(~available[:, None], 0)
        return native_logits.float() + F.linear(delta, head.weight.float())[:, None]
