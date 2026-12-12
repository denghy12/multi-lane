"""Predict whether to admit each teacher correction before re-pooling a complete image."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.emotic.d9_full_train_oof_fit import prepare_for_model
from scripts.emotic.d9_vi_strict import STEP

HIDDEN = 32
SEED = 1
LEARNING_RATE = .003
DECAY = .01
STEPS = 100
INPUTS = ('scores','cls')
ACTIONS = ('hard','soft','direct')
POLICIES = tuple(f'{x}_{a}' for x in INPUTS for a in ACTIONS)


@dataclass
class Batch:
    raw: torch.Tensor
    aligned: torch.Tensor
    face: torch.Tensor
    owner: torch.Tensor
    features: torch.Tensor
    shift: torch.Tensor
    error: torch.Tensor
    scores: torch.Tensor

    @classmethod
    def make(cls, model, raw, face, counts, q, native):
        """The image input before the gate MLP is affine in the correction switches."""
        raw = torch.as_tensor(raw,dtype=torch.double)
        face = torch.as_tensor(face,dtype=torch.bool)
        lengths = torch.as_tensor(counts, dtype=torch.long)
        owner = torch.arange(len(counts)).repeat_interleave(lengths)
        stage = SimpleNamespace(cls=raw, roster_reliable=face, image_ids=range(len(counts)),
                                roster_inverse=owner, inverse=owner, score_rows=torch.arange(len(raw)))
        prep = prepare_for_model(stage, model, native)
        w, b = model.head_weights[0], model.head_biases[0]
        p = F.linear(prep.aligned, w, b).sigmoid()
        p[~face,2] = 0.
        q = torch.as_tensor(q, dtype=torch.double)
        if not torch.isfinite(q).all() or q.shape != p[:,0].shape or ((q<0)|(q>1)).any():
            raise ValueError('Invalid teacher probabilities')
        error = STEP*(q[:,None,:]-p)
        error[~face,2] = 0.
        scores = torch.cat((p.flatten(1), q, face.double()[:,None]),dim=1)
        # For a fold-trained view, invert the alignment on the k class directions
        # only. This includes Full when that fold has a different Full head.
        basis = []
        pinv = model.full_pseudoinverse
        for v, weight in enumerate(torch.as_tensor(native[0],dtype=torch.double)):
            diff = weight-w
            core = torch.eye(len(w),dtype=w.dtype)+diff@pinv
            move = w.T - pinv @ torch.linalg.solve(core,diff@w.T)
            torch.testing.assert_close(move+pinv@(diff@move),w.T,rtol=0,atol=1e-9)
            basis.append(move.T@model.pca_basis)
        nfaces = torch.bincount(owner[face], minlength=len(counts))
        denom = torch.stack((lengths,lengths,nfaces.clamp_min(1)),dim=1)
        shifts = error.unsqueeze(-1) * torch.stack(basis)[None] / denom[owner,:,None,None]
        shift = F.pad(shifts.transpose(1,2).flatten(2),(0,1))
        raw = raw.clone()
        raw[~face,2] = 0.
        return cls(raw.flatten(1),prep.aligned,face,owner,model._input(prep),shift,error,scores)

    @classmethod
    def join(cls,parts):
        data = {f:torch.cat([getattr(p,f) for p in parts]) for f in cls.__annotations__}
        starts = np.cumsum([0]+[len(p.features) for p in parts[:-1]])
        data['owner'] = torch.cat([p.owner+int(s) for s,p in zip(starts,parts)])
        return cls(**data)

    def predict(self, model, alpha):
        # Keep a differentiable path to alpha only, including image-level pooling.
        change = (self.shift*alpha[:,:,None]).sum(1)
        features = self.features.index_add(0,self.owner,change)
        gate,_ = model._gate(features,len(features))
        x = self.aligned + (self.error*alpha[:,None,:])@model.head_weights[0]
        state = SimpleNamespace(aligned=x, score_inverse=self.owner,score_reliable=self.face)
        return model._readout(state,gate)

    @torch.no_grad()
    def endpoints(self, model):
        """All terms on versus removing only this person's c-th term.

        Recomputes that image's entire gate input for each counterfactual.
        Reports the effect on that person's own c-th score, holding all other
        switches fixed. These marginal scores never substitute for final logits.
        """
        w, b = model.head_weights[0], model.head_biases[0]
        full = self.features.index_add(0,self.owner,self.shift.sum(1))
        on = self.predict(model,torch.ones_like(self.scores[:,:len(w)]))
        x = self.aligned+self.error@w
        result = []
        for c in range(len(w)):
            minus = full[self.owner]-self.shift[:,c]
            gate,_ = model._gate(minus,len(minus))
            fused = (model.effective(gate,self.face) *
                     (x-self.error[:,:,c,None]*w[c])).sum(1)
            result.append(fused@w[c]+b[c])
        return on, torch.stack(result,dim=1)


def gains(on, without, labels):
    """Positive iff retaining the one term lowers per-emotion BCE."""
    return F.binary_cross_entropy_with_logits(without,labels,reduction='none')-F.binary_cross_entropy_with_logits(
        on,labels,reduction='none')


def fit_scaling(data, rows):
    values = torch.cat((data.scores,data.raw),1)[rows]
    center = values.mean(0)
    scale = values.std(0,unbiased=False).clamp_min(1e-5)
    # Mask missing face scores after scaling. Do not impute evidence.
    k = data.error.shape[-1]
    reliable = data.face[rows]
    for sl in (slice(2*k,3*k),slice(-512,None)):
        active = values[reliable,sl]
        if len(active):
            center[sl] = active.mean(0)
            scale[sl] = active.std(0,unbiased=False).clamp_min(1e-5)
    return center,scale


def transform(data, scaling):
    center,scale = scaling
    values = ((torch.cat((data.scores,data.raw),1)-center)/scale).clamp(-6.,6.)
    k = data.error.shape[-1]
    values[~data.face,2*k:3*k] = 0.
    values[~data.face,-512:] = 0.
    scores, tokens = values.split((data.scores.shape[1],data.raw.shape[1]),dim=1)
    # Scale the full CLS block so dimensionality alone does not dominate scores.
    return scores,tokens*(scores.shape[1]/tokens.shape[1])**.5


class Selector(nn.Module):
    def __init__(self, width, classes, with_cls):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            self.score = nn.Linear(width,HIDDEN,dtype=torch.double)
            self.out = nn.Linear(HIDDEN,classes,dtype=torch.double)
            nn.init.zeros_(self.out.bias)
            self.cls = nn.Linear(3*512,HIDDEN,bias=False,dtype=torch.double) if with_cls else None
            if with_cls:
                nn.init.zeros_(self.cls.weight)

    def forward(self,x):
        scores,tokens = x
        hidden = self.score(scores)
        if self.cls is not None:
            hidden = hidden+self.cls(tokens)
        return self.out(F.gelu(hidden))


def fit(data, model, rows, targets, steps):
    """Same fixed fold data, teacher, gate, initial score model and update budget."""
    if not targets.any(1).all() or not ((targets==0)|(targets==1)).all():
        raise ValueError('Use original supervised task people only')
    model.requires_grad_(False).eval()
    counts = torch.bincount(data.owner[rows],minlength=len(data.features))
    if not (counts>0).all():
        raise ValueError('Missing supervised original')
    person = 1./counts[data.owner[rows]].double()
    person = person/person.mean()
    scaling = fit_scaling(data,rows)
    x = transform(data,scaling)
    on,without = data.endpoints(model)
    delta = gains(on[rows],without[rows],targets)
    weights = person[:,None]*delta.abs()
    weights = weights/weights.mean().clamp_min(1e-12)
    states,trace = {},{}
    for scope in INPUTS:
        for kind in ('benefit','direct'):
            net = Selector(data.scores.shape[1],targets.shape[1],scope=='cls')
            opt = torch.optim.AdamW(net.parameters(),lr=LEARNING_RATE,weight_decay=DECAY)
            values = []
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                logits = net(x)
                if kind=='benefit':
                    # A unit of gain has the same weight as a unit of harm.
                    loss = F.binary_cross_entropy_with_logits(logits[rows],(delta>0).double(),weight=weights)
                else:
                    final = data.predict(model,logits.sigmoid())
                    loss = F.binary_cross_entropy_with_logits(final[rows],targets,weight=person[:,None])
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss')
                loss.backward()
                opt.step()
                values.append(loss.item())
            name = scope+'_'+kind
            states[name] = net.eval().state_dict()
            trace[name] = [values[0],values[-1]]
    result = dict(scaling=scaling,states=states)
    alphas = infer(data,result)
    # These averages are controls only. Neither labels nor split moments are
    # consulted when applying a trained selector at deployment.
    result['means'] = {k:v[rows].mean(0) for k,v in alphas.items()}
    return result,trace,delta


@torch.no_grad()
def infer(data, result):
    x = transform(data,result['scaling'])
    outputs = {}
    for scope in INPUTS:
        for kind in ('benefit','direct'):
            net = Selector(data.scores.shape[1],data.error.shape[2],scope=='cls')
            net.load_state_dict(result['states'][scope+'_'+kind])
            p = net.eval()(x).sigmoid()
            if kind=='benefit':
                outputs[scope+'_hard'] = (p>=.5).double()
                outputs[scope+'_soft'] = p
            else:
                outputs[scope+'_direct'] = p
    return outputs
