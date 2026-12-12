"""Diagnostic only. Binary person x emotion switches before mixing; no model fitting."""
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import expit

from scripts.emotic.d9_b_order_predict import native_displacement
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_vi_strict import STEP

MAX_BITS = 10
SWEEPS = 3


@lru_cache(None)
def binary(bits):
    if bits > MAX_BITS:
        raise ValueError('Too many joint switches')
    return ((np.arange(1 << bits)[:, None] >> np.arange(bits)) & 1).astype(bool)


class FrozenHead:
    """Cache linear changes up to the gate input, never the final mixing ratios."""
    def __init__(self, stage, model, q):
        self.stage, self.gate = stage, model
        self.prepared = model.prepare(stage)
        self.w = model.head_weights[0]
        self.b = model.head_biases[0]
        self.k = len(self.b)
        self.x = self.prepared.aligned
        self.face = self.prepared.score_reliable
        self.features = model._input(self.prepared)
        self.owner = self.prepared.score_inverse
        self.counts = np.asarray(stage.counts)
        self.offsets = np.r_[0, self.counts.cumsum()]
        # Delta for each teacher loss term separately. One bit controls all views.
        prob = torch.sigmoid(self.x @ self.w.T + self.b)
        error = torch.as_tensor(q, dtype=torch.double)[:,None,:] - prob
        error[~self.face,2] = 0.
        self.delta = STEP * error.transpose(1,2).unsqueeze(-1) * self.w[None,:,None,:]
        self.dx = self.inverse(self.delta.flatten(0,1)).reshape_as(self.delta)
        counts = torch.as_tensor(self.counts,dtype=torch.double)
        faces = torch.bincount(self.owner[self.face], minlength=len(counts)).double()
        denom = torch.stack((counts,counts,faces.clamp_min(1)), dim=1)
        projected = (self.dx @ model.pca_basis) / denom[self.owner,None,:,None]
        self.shift = torch.nn.functional.pad(projected.flatten(2),(0,1))

    def inverse(self, delta):
        change, _ = native_displacement(delta.contiguous().numpy(),self.gate.head_weights.numpy(),
                                        self.gate.full_pseudoinverse.numpy())
        return torch.from_numpy(change)

    def replay(self, mask):
        # Repeat full native CLS pooling and forward for the proposed joint solution.
        if mask.shape != (len(self.x),self.k) or not np.isin(mask,[0,1]).all():
            raise ValueError('Invalid acceptance mask')
        diff = (self.delta*torch.as_tensor(mask)[:,:,None,None]).sum(1)
        raw = torch.as_tensor(self.stage.cls, dtype=torch.double) + self.inverse(diff)
        state = self.gate.prepare(SimpleNamespace(**{**vars(self.stage),'cls':raw}))
        torch.testing.assert_close(state.aligned,self.x+diff,rtol=0,atol=1e-9)
        return self.gate.forward_prepared(replace(state,aligned=self.x+diff))[0].numpy()

    def group(self, image):
        return slice(self.offsets[image],self.offsets[image+1])

    def options(self, image, masks):
        """Exact network forward for a batch of joint masks on the same original."""
        sl = self.group(image)
        a,n,k = masks.shape
        if n != self.counts[image] or k != self.k:
            raise ValueError('Mask omits a person or emotion')
        mask = torch.as_tensor(masks,dtype=torch.double)
        features = self.features[image] + mask.flatten(1) @ self.shift[sl].flatten(0,1)
        weights = self.gate._gate(features,a)[0]
        x = self.x[sl] + torch.einsum('ank,nkvd->anvd',mask,self.delta[sl])
        state = replace(self.prepared,aligned=x.flatten(0,1),
                        score_reliable=self.face[sl].repeat(a),
                        score_inverse=torch.arange(a).repeat_interleave(n))
        return self.gate._readout(state,weights).view(a,n,k).numpy()

    def bounds(self, image):
        """Outer score intervals for large images, relaxing binary switches to [0,1].

        Center each switch at 1/2. X and the first linear layer move affinely.
        GELU remainder <= .4 * radius^2 (max absolute second derivative < .8).
        For the weighted mean of X under softmax, the first derivative is a
        covariance. Its second directional derivative is E[(X-EX)(D-ED)^2].
        The error below bounds the curvature, the input cross term, and the
        gate logit remainder, using Var(D) <= range(D)^2/4.
        """
        sl = self.group(image)
        n = int(self.counts[image])
        linear, act, last = self.gate.network
        if not isinstance(act,torch.nn.GELU) or act.approximate!='none':
            raise ValueError('Unexpected activation')
        half = self.shift[sl].flatten(0,1)*.5
        z = linear(self.features[image]+half.sum(0))
        dz = half @ linear.weight.T
        derivative = torch.special.ndtr(z) + z*torch.exp(-z.square()*.5)/np.sqrt(2*np.pi)
        ds = ((dz*derivative) @ last.weight.T).reshape(n*self.k,2,-1)
        rem = (.4*dz.abs().sum(0).square() @ last.weight.abs().T).reshape(2,-1)
        # Full score stays at one; its derivative and remainder vanish.
        r = (ds.abs().sum(0)+rem).amax(0)
        logits = torch.cat((torch.ones_like(rem[:1]),last(act(z)).reshape(2,-1)))
        logits = logits[None].repeat(n,1,1)
        logits[~self.face[sl],2] = -torch.inf
        w = logits.softmax(1)
        dx = self.delta[sl]*.5
        x = self.x[sl]+dx.sum(1)
        avg = (w*x).sum(1)
        center = avg @ self.w.T+self.b
        # Coefficients for all people's switches, including changes in the gate.
        cov = w[:,1:]*(x[:,1:]-avg[:,None])
        via_gate = torch.einsum('nvd,mvd->nmd',cov,ds)
        own = (dx*w[:,None]).sum(2)
        diag = torch.arange(n)
        via_gate[diag[:,None],diag[:,None]*self.k+torch.arange(self.k)] += own
        radius = (via_gate @ self.w.T).abs().sum(1)
        span = x.amax(1)-x.amin(1)
        magnitude = dx.abs().sum(1).amax(1)
        # range(D)<=2*r. First-order gate remainder uses range<=2*max(rem).
        residue = .5*span*(r.square()+rem.amax(0))+magnitude*r
        radius += residue @ self.w.abs().T + 1e-9
        return (center-radius).numpy(), (center+radius).numpy()


def ap_options(background, truth, proposals, labels, positives):
    """Sum of AP fractions after inserting an image into each outside ranking.

    For each inserted person use suffix sums for all outside positives whose
    precision changes. Use real logits for search, official float32 AP on replay.
    """
    result = np.zeros(len(proposals))
    for c,total in enumerate(positives):
        if not total:
            continue
        order = np.argsort(-background[:,c],kind='quicksort')
        ext = -background[order,c]
        y = truth[order,c]
        pc = np.r_[0.,y.cumsum()]
        ranks = np.arange(1.,len(y)+1.)
        proposed = -proposals[:,:,c]
        perm = np.argsort(proposed,axis=1)
        where = np.searchsorted(ext,np.take_along_axis(proposed,perm,axis=1),side='right')
        classes = labels[perm,c]
        inside = 0.
        score = np.zeros(len(proposals))
        for j, (at, bit) in enumerate(zip(where.T,classes.T)):
            # Outside positives shift down one rank, and gain 'bit' in numerator.
            after = y/(ranks+j+1)
            diff = after-y/(ranks+j)
            terms = np.stack([diff*pc[1:], diff, after])
            suffix = np.pad(terms[:,::-1].cumsum(1)[:,::-1],((0,0),(0,1)))
            score += suffix[0,at] + inside*suffix[1,at]+bit*suffix[2,at]
            inside += bit
            score += bit*(pc[at]+inside)/(at+j+1)
        result += score/(total+1e-8)
    return result


def optimistic_ap(lo, hi, y):
    """Independent favorable class scores, positives first in any float32 tie."""
    p = torch.as_tensor(np.where(y,hi,lo)).float().sigmoid().numpy()
    order = np.lexsort((-y,-p),axis=0)
    ranked = np.take_along_axis(y,order,axis=0)
    return 100.*(ranked*ranked.cumsum(0)/np.arange(1,len(y)+1)[:,None]).sum(0)/(y.sum(0)+1e-8)


def switch_mask(on,off,y,valid):
    mask = ((on-off)*(2*y-1)>=0)
    mask[~valid] = True
    return mask



def search(head, y, rows, *, sweeps=SWEEPS):
    """Coordinate ascent over images for a single task head of the final roster."""
    valid = rows>=0
    k = head.k
    order = np.flatnonzero(valid)
    order = order[np.argsort(rows[order])]
    on_mask = np.ones(y.shape, bool)
    off_mask = np.zeros(y.shape, bool)
    off = head.replay(off_mask)
    on = head.replay(on_mask)
    # A separate endpoint control. Its columns need not share a feasible CLS.
    direct = switch_mask(on,off,y,valid)
    endpoint = np.where(direct,on,off)
    sign = head.replay(direct)
    # Non-scored people always retain the ordinary correction in selective policies.
    quiet = ~valid[:,None] & on_mask
    starts = [direct,on_mask,quiet]
    start_logits = [sign,on,head.replay(quiet)]
    def score(a):
        return float(batch_map(a[None,order],y[order])[0])
    scores = list(map(score,start_logits))
    initial = int(np.argmax(scores))
    masks = starts[initial].copy()
    z = start_logits[initial].copy()
    best, best_mask = z.copy(), masks.copy()
    trace = [scores[initial]]
    lo, hi = z.copy(), z.copy()
    joint = {}
    large = []
    for image,n in enumerate(head.counts):
        sl = head.group(image)
        good = valid[sl]
        if not good.any():
            continue
        bits = k*int(good.sum())
        if bits<=MAX_BITS:
            actions = np.ones((2**bits,n,k),bool)
            actions[:,good] = binary(bits).reshape(-1,good.sum(),k)
            pred = head.options(image,actions)
            np.testing.assert_allclose(pred[-1],on[sl],rtol=0,atol=1e-9)
            np.testing.assert_allclose(pred[0],start_logits[2][sl],rtol=0,atol=1e-9)
            joint[image] = actions,pred
            lo[sl],hi[sl] = pred.min(0)-1e-9,pred.max(0)+1e-9
        else:
            large.append(image)
            lo[sl],hi[sl] = head.bounds(image)
    history = [best_mask.copy()]
    rng = np.random.default_rng(1)
    for sweep in range(sweeps):
        for image in rng.permutation(len(head.counts)):
            sl = head.group(image)
            good = valid[sl]
            if not good.any():
                continue
            outside = valid.copy()
            outside[sl] = False
            labels = y[sl][good]
            # Compare full joint assignments on smaller images. On large groups
            # each substep changes all k bits of one person, re-scoring everyone.
            for person in ([None] if image in joint else rng.permutation(np.flatnonzero(good))):
                if person is None:
                    choices, pred = joint[image]
                else:
                    choices = np.repeat(masks[None,sl,:],2**k,axis=0)
                    choices[:,person] = binary(k)
                    pred = head.options(image,choices)
                    if (pred < lo[sl]).any() or (pred > hi[sl]).any():
                        raise ValueError('Interval violated by a large-image assignment')
                proposals = np.concatenate((z[None,sl,:],pred),axis=0)[:,good,:]
                changes = ap_options(z[outside], y[outside], proposals, labels, y[valid].sum(0))
                take = int(changes.argmax())
                if changes[take] > changes[0]+1e-13:
                    z[sl] = pred[take-1]
                    masks[sl] = choices[take-1]
        replay = head.replay(masks)
        np.testing.assert_allclose(z,replay,atol=1e-9,rtol=0.)
        z = replay
        obtained = score(z)
        if obtained > max(trace):
            best, best_mask = z.copy(), masks.copy()
        trace.append(obtained)
        if np.array_equal(masks,history[-1]):
            break
        history.append(masks.copy())
    for logit in [on,sign,best,start_logits[2]]:
        if (logit<lo).any() or (logit>hi).any():
            raise ValueError('Unbounded output')
    upper = optimistic_ap(lo[order],hi[order],y[order])
    if max(trace)>upper.mean()+1e-8:
        raise ValueError('Inconsistent outer bound')
    audit = dict(joint_images=len(joint),large_images=len(large),start=initial,
                 start_scores=scores,trace=trace,upper_class_ap=upper.tolist(),
                 accepted=int(best_mask[valid].sum()),total=int(y[valid].size))
    return dict(off=off,on=on,endpoint=endpoint,local=sign,search=best,
                lower_logits=lo,upper_logits=hi,local_mask=direct,search_mask=best_mask),audit
