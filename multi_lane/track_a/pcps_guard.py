"""PCPS interventions on a read-only scene lane at block ten."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from multi_lane.track_a.pcps import Offset, LAYER


ARMS = ('Frozen', 'Q01', 'Q05', 'Q10', 'R01', 'R05', 'R10')
SCALES = (.01, .05, .10)


def bounded(change, anchor, alpha):
    """Per selector, cap the norm of the applied update at alpha * ||anchor||."""
    r = anchor.norm(dim=-1, keepdim=True)
    return alpha * change * (r / change.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.)


class GuardBank(nn.Module):
    """A single batched contraction, independent parameters and gradients per arm."""
    def __init__(self, t):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1701)
            module = [Offset() for _ in range(t+1)][-1]
        self.paths = nn.ModuleList(copy.deepcopy(module) for _ in ARMS)
        self.register_buffer('alpha', torch.tensor(SCALES).reshape(3,1,1,1))

    def linear(self, name, x):
        layers = [getattr(p, name) for p in self.paths]
        w = torch.stack([l.weight for l in layers])
        y = torch.bmm(x, w.transpose(1,2))
        if layers[0].bias is not None:
            y = y + torch.stack([l.bias for l in layers])[:,None]
        return y

    def forward(self, q, image, condition):
        k,b,n,w = len(ARMS),*q.shape
        u = self.linear('cond',condition[None].expand(k,-1,-1))
        low = self.linear('down',q.reshape(1,b*n,w).expand(k,-1,-1))
        raw = self.linear('up',low.tanh()*F.gelu(u).repeat_interleave(n,1)).reshape(k,b,n,w)
        change = torch.cat((raw[:1],bounded(raw[1:4],q,self.alpha),raw[4:]),0)
        # The last row is always the unaltered read, with no learned parameters.
        queries = torch.cat((q+change,q[None]),0)
        queries = queries.transpose(0,1).reshape(b,(k+1)*n,w)
        attn = torch.bmm(queries,image.transpose(1,2)).mul(w**-.5).softmax(-1)
        summaries = torch.bmm(attn,image).reshape(b,k+1,n,w).transpose(0,1)
        original = summaries[-1:].detach()
        resid = bounded(summaries[4:7]-original,original,self.alpha)
        merged = torch.cat((summaries[:4],original+resid,original),0)
        with torch.no_grad():
            rel = change.norm(dim=-1)/q.norm(dim=-1).clamp_min(1e-12)
            impact = (merged[:-1]-original).norm(dim=-1)/original.norm(dim=-1).clamp_min(1e-12)
        return merged, rel, impact


def conditions(crops, mask):
    body, face = crops.float().unbind(1)
    flag = mask.reshape(-1,1).bool()
    face = F.layer_norm(face.masked_fill(~flag,0.),(512,))
    return torch.cat((F.layer_norm(body,(512,)), face.masked_fill(~flag,0.),flag.float()),1)


@torch.no_grad()
def encode_cache(net, images, t):
    """Only the CLS recurrence depends on the block-10 read after drop-and-replace.
    Blocks 11 and 12 see the same selectors and frozen visual tokens under every arm.
    """
    tower = net.visual_encoder
    assert net.num_prompt_layers <= LAYER and net.normalize == 'pre-head'
    net.adapter_bank.reset_auxiliary_metrics()
    with torch.autocast('cuda',dtype=torch.float16):
        tokens = net._visual_tokens(images)
        state = net._initial_lane_tokens(len(images),[t])
        cache = {}
        for i,block in enumerate(tower.transformer.resblocks):
            if i == LAYER:
                cache['cls'] = state[0,:,:1].float().contiguous()
                cache['q'] = block.ln_1(state)[0,:,1:].float().contiguous()
                cache['image'] = net.adapter_bank.adapted_tokens_for_layer(
                    i,block.ln_1(tokens),[t])[0].float().contiguous()
            probe = {} if i > LAYER else None
            state = net._lane_block(block,tokens,state,[t],i,pcps_probe=probe)
            if probe is not None:
                cache[str(i)] = probe['summary'][0].contiguous()
            if i < 11:
                tokens = block(tokens.transpose(0,1)).transpose(0,1)
        last = tower.ln_post(state) @ tower.proj
        cache['native'] = F.normalize(last[0,:,0].float(),dim=-1)
    return cache


def tail(net,t,cls,summaries):
    # Only CLS participates in the residual. Compute its attention query only.
    k,b = summaries[0].shape[:2]
    h = cls.unsqueeze(0).expand(k,-1,-1,-1)
    for i,s in enumerate(summaries,LAYER):
        block = net.visual_encoder.transformer.resblocks[i]
        att = block.attn
        w,bias = att.in_proj_weight,att.in_proj_bias
        width = w.shape[1]
        norm = block.ln_1(h)
        keys = torch.cat((norm,s),2)
        shape = (k,b,-1,net.num_heads,net.head_dim)
        q = F.linear(norm,w[:width],bias[:width]).reshape(shape).transpose(2,3)
        keys,values = F.linear(keys,w[width:],bias[width:]).chunk(2,-1)
        keys = keys.reshape(shape).transpose(2,3)
        values = values.reshape(shape).transpose(2,3)
        prob = ((q@keys.transpose(-2,-1))*net.head_dim**-.5).softmax(-1)
        update = (prob@values).transpose(2,3).reshape(k,b,1,width)
        h = h + att.out_proj(update)
        h = h + block.mlp(block.ln_2(h))
    return F.normalize((net.visual_encoder.ln_post(h[:,:,0]) @ net.visual_encoder.proj).float(),dim=-1)


def readout(net,bank,t,cache,idx,cond,anchor=None):
    def get(key):
        return cache[key].index_select(0,idx)
    summary,rel,impact = bank(get('q'),get('image'),cond)
    n = len(summary)
    z = tail(net,t,get('cls'),(summary,get('10')[None].expand(n,-1,-1,-1),
                              get('11')[None].expand(n,-1,-1,-1)))
    # The same FP32 tail is used on both sides. Preserve the exact historical
    # native readout (including its autocast rounding) at zero offset.
    if anchor is None:
        anchor = get('native')
    delta = z[:-1]-z[-1:].detach()
    unit = F.normalize(anchor[None]+delta,dim=-1)
    result = anchor[None]+(unit-F.normalize(anchor[None],dim=-1))
    return result,rel,impact
