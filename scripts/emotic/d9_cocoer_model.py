"""Task 0 controls for CocoER-style per-person updates at a fixed fusion readout."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def make_maps(model, kind):
    """Maps are in the project's Full, Person, Face order and share the old Full readout."""
    if kind not in ('affine', 'cocoer'):
        raise ValueError(f'Unknown view mapping: {kind}')
    weight, bias = model.head_weights[0].detach(), model.head_biases[0].detach()
    classes, width = weight.shape
    maps = nn.ModuleList()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        for _ in range(3):
            linear = nn.Linear(width, width, dtype=weight.dtype)
            readout = nn.Linear(width, classes, dtype=weight.dtype)
            with torch.no_grad():
                nn.init.eye_(linear.weight)
                linear.bias.zero_()
                readout.weight.copy_(weight)
                readout.bias.copy_(bias)
            if kind == 'affine':
                layers = [nn.Identity(), linear, nn.Identity(), nn.Identity(), readout]
            else:
                layers = [nn.GELU(), linear, nn.GELU(), nn.LayerNorm(width, dtype=weight.dtype), readout]
            maps.append(nn.Sequential(*layers))
            readout.requires_grad_(False)
    return maps


def _hidden(maps, aligned):
    return torch.stack([head[:-1](aligned[:, i]) for i, head in enumerate(maps)], dim=1)


def fit_maps(model, prepared, image_ids, reliable, smoke=False):
    """Learn compatible hidden coordinates solely from frozen TRAIN features and their native scores."""
    maps = make_maps(model, 'cocoer')
    aligned = prepared.aligned.detach()
    n = len(aligned)
    owners = prepared.owners
    face = torch.as_tensor(reliable)
    if face.shape != (n,) or face.dtype != torch.bool:
        raise ValueError('One boolean face validity flag per target is required')
    active = torch.stack((torch.ones_like(face), torch.ones_like(face), face), dim=1)
    count = torch.bincount(owners, minlength=len(image_ids))
    if not (count > 0).all() or len(count) != len(image_ids):
        raise ValueError('Incomplete original image roster')
    mass = active / active.sum(1, keepdim=True).to(aligned.dtype)
    mass = mass / (len(image_ids) * count[owners, None])
    full = model.head_weights[0].detach()
    bias = model.head_biases[0].detach()
    native = F.linear(aligned, full, bias)
    opt = torch.optim.AdamW([p for p in maps.parameters() if p.requires_grad], lr=.001, weight_decay=.01)
    history = []
    steps = 2 if smoke else 30
    for step in range(steps + 1):
        with torch.set_grad_enabled(step < steps):
            mapped = _hidden(maps, aligned)
            featured = ((aligned - mapped).square().mean(2) * mass).sum()
            predicted = F.linear(mapped, full, bias)
            logit = ((native - predicted).square().mean(2) * mass).sum()
            loss = featured + logit
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite hidden-map distillation loss')
        history.append(dict(step=step, hidden_mse=float(featured.detach()), logit_mse=float(logit.detach())))
        if step < steps:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return maps.requires_grad_(False).eval(), dict(steps=steps, hidden_width=full.shape[1],
               images=len(image_ids), people=n, valid_faces=int(face.sum()), history=history,
               optimizer='AdamW', lr=.001, weight_decay=.01, seed=1, labels_used=False)


def predict_pair(model, prepared, maps, q, reliable, inside_lr=1.):
    """Switch only the temporary workspace update, retaining the same per-dimension fusion weights."""
    from scripts.emotic.d9_cocoer_operator import refine_batch

    raw, gates = prepared.aligned.detach(), prepared.weights.detach()
    q = torch.as_tensor(q, dtype=raw.dtype)
    face = torch.as_tensor(reliable)
    if len(raw) == 0 or face.shape != (len(raw),) or face.dtype != torch.bool:
        raise ValueError('One face-valid flag per scored person required')
    if q.shape != (len(raw), model.head_weights.shape[1]):
        raise ValueError('Expected a teacher probability for each person and class')
    weight, bias = model.head_weights[0].detach(), model.head_biases[0].detach()
    off, on = [], []
    valid_delta, valid_channels = 0., 0
    qp_norm = 0.
    eliminated = torch.zeros(3, dtype=torch.long)
    for start in range(0, len(raw), 32):
        idx = slice(start, start+32)
        refined = refine_batch(raw[idx], maps, q[idx], face[idx], inside_lr=inside_lr)
        with torch.no_grad():
            diagnostics = refined['diagnostics']
            qp_norm += float(diagnostics['weight_direction'].norm(dim=1).sum())
            eliminated += torch.bincount(diagnostics['elimination_order'][:, 0], minlength=3)
            before, after = refined['before'].detach(), refined['after'].detach()
            off.append(F.linear((before * gates[idx]).sum(1), weight, bias).numpy())
            on.append(F.linear((after * gates[idx]).sum(1), weight, bias).numpy())
            mask = torch.ones_like(before[:, :, :1], dtype=torch.bool)
            mask[:, 2, 0] = face[idx]
            valid_delta += float(((after - before).abs() * mask).sum())
            valid_channels += int(mask.sum()) * before.size(-1)
    off, on = np.concatenate(off), np.concatenate(on)
    if not (np.isfinite(off).all() and np.isfinite(on).all()):
        raise ValueError('Nonfinite effect of the workspace update')
    report = dict(people=len(face), reliable_faces=int(face.sum()), inside_lr=inside_lr,
                  pseudo_positive_rate=(q > .3).double().mean(0).tolist(),
                  people_without_pseudo_positive=int((q <= .3).all(1).sum()),
                  first_eliminated_full_person_face=eliminated.tolist(),
                  qp_weight_direction_mean_norm=qp_norm / len(face),
                  valid_hidden_mean_abs_change=valid_delta / valid_channels,
                  logit_mean_abs_change=np.abs(on - off).mean(0).tolist())
    return off, on, report
