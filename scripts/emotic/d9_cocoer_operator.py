"""Inference-time workspace adapted from bisno/CocoER, models_sw.py at dac8fc1.

Use the published two backward passes around the temporary prediction-layer
update. Do not build a new loss graph between them. The official last-layer
Tensor.data reassignment leaves its old forward graph's saved transposed
weight in place. A source-level reference test exercises that distinction.
"""
import numpy as np
import torch
from torch.nn import functional as F


def _shared_direction(gradients, costs):
    """Official cal_grad: simplex QP, then row normalize and mean over classes."""
    from cvxopt import matrix
    from cvxopt.solvers import qp

    count, classes, width = gradients.shape
    g = matrix(np.ascontiguousarray(gradients.reshape(count, -1), dtype=np.float64))
    weights = qp(g * g.T, -matrix(np.asarray(costs, dtype=np.float64)),
                 matrix(-np.eye(count)), matrix(np.zeros(count)),
                 matrix(np.ones((1, count))), matrix(1.0), options={'show_progress': False})
    if weights['status'] != 'optimal':
        raise RuntimeError(f"CocoER workspace QP failed: {weights['status']}")
    descent = -(np.asarray(g).T @ np.asarray(weights['x']).ravel()).reshape(classes, width)
    return F.normalize(torch.from_numpy(descent).float(), dim=1).mean(0)


@torch.inference_mode(False)
def refine_batch(x, maps, pseudo_prob, face_reliable, inside_lr=1.0):
    """Reset each person's parameters analytically; input view order is Full/Person/Face.

    Each of three maps has the official [activation, Linear, activation, norm,
    Linear] layout. Identity activations/norm implement the anchored control.
    """
    x = torch.as_tensor(x).detach()
    prob = torch.as_tensor(pseudo_prob, device=x.device).detach()
    face = torch.as_tensor(face_reliable, device=x.device)
    if (x.ndim != 3 or len(maps) != 3 or x.shape[1] != 3 or not x.shape[0]
            or prob.ndim != 2 or prob.shape[0] != len(x) or face.shape != (len(x),)
            or face.dtype != torch.bool or not torch.isfinite(x).all() or not torch.isfinite(prob).all()
            or (prob < 0).any() or (prob > 1).any() or not np.isfinite(inside_lr) or inside_lr < 0):
        raise ValueError('Expected finite per-person CLS, teacher probabilities and reliable-face flags')
    # utils.DiscreteLoss.prepare_dynamic_weights computes its weights in float32
    # even if the forward uses a higher-precision representation.
    target = (prob > 0.3).float()
    weights = torch.where(target.bool(), 1. / torch.log(target + 1.2), 0.0001)
    originals, updates, base_logits, gradients, losses = [], [], [], [], []
    for view, net in enumerate(maps):
        with torch.no_grad():
            inputs = net[0](x[:, view])
            pre = net[1](inputs)
        with torch.enable_grad():
            pre = pre.detach().requires_grad_(True)
            hidden = net[3](net[2](pre))
            z = net[4](hidden)
            l = F.binary_cross_entropy_with_logits(z, target.to(z), weight=weights.to(z), reduction='none')
            error, pre_grad = torch.autograd.grad(l.sum(), (z, pre))
        with torch.no_grad():
            # For one example, dW = pre_grad outer inputs and db = pre_grad.
            # Revisiting the same input after the affine step subtracts
            # lr * (||inputs||²+1) * pre_grad from its pre-activation.
            updated_pre = pre - inside_lr * (inputs.square().sum(1, keepdim=True) + 1.) * pre_grad
            newer = net[3](net[2](updated_pre))
            if view == 2:
                newer = torch.where(face[:, None], newer, hidden)
            originals.append(hidden.detach())
            updates.append(newer)
            base_logits.append(z.detach())
            losses.append(l.detach().sum(1))
            gradients.append(error.detach())
    before, after = torch.stack(originals, 1), torch.stack(updates, 1)
    logits = torch.stack(base_logits, 1)
    costs = torch.stack(losses, 1).cpu().numpy()
    errors = torch.stack(gradients, 1).cpu().numpy()
    features = before.cpu().numpy()
    flags = face.cpu().numpy()
    direction_w, direction_b, eliminated = [], [], []
    for i in range(len(x)):
        # First tie in the upstream order wins (head, body, context).
        active = [2, 1, 0] if flags[i] else [1, 0]
        gw = errors[i, :, :, None] * features[i, :, None, :]
        gb = errors[i, :, :, None]
        weight_d = torch.zeros(before.shape[-1], dtype=torch.float32)
        bias_d = torch.zeros(1, dtype=torch.float32)
        removed = []
        # With Face unavailable, applying competition down to one survivor
        # requires one QP round on Full and Person.
        while len(active) > 1:
            weight_d += _shared_direction(gw[active], costs[i, active])
            bias_d += _shared_direction(gb[active], costs[i, active])
            removed.append(active.pop(int(np.argmax(costs[i, active]))))
        eliminated.append(removed + active + ([-1] if not flags[i] else []))
        direction_w.append(weight_d)
        direction_b.append(bias_d)
    dw = torch.stack(direction_w).to(before)
    db = torch.stack(direction_b).to(before)
    with torch.no_grad():
        # The official last-layer update is shared across views and classes.
        # The final classifier consumes hidden activations, but its temporary
        # branch-head predictions additionally test the two QP stages.
        temporary_logits = torch.stack([net[4](after[:, v]) for v, net in enumerate(maps)], 1)
        temporary_logits -= inside_lr * ((after * dw[:, None]).sum(-1, keepdim=True) + db[:, None])
        temporary_logits[:, 2] = torch.where(face[:, None], temporary_logits[:, 2], logits[:, 2])
    return dict(before=before, after=after, logits=logits, temporary_logits=temporary_logits,
                diagnostics=dict(weight_direction=dw, bias_direction=db,
                                 elimination_order=torch.tensor(eliminated, device=x.device),
                                 pseudo_positive=target.sum(1), per_view_loss=torch.from_numpy(costs)))
