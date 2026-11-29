"""Bounded per-task fusion parameters carried by the same model as the branches."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import torch
from torch import nn
from multi_lane.track_a.task_patch_fusion import bounded_score
from multi_lane.track_a.r1_crossvit import VIEWS

NAMES = ('ordinary', 'first', 'second', 'attention')


class OnlineRule(nn.Module):
    def __init__(self, dynamic):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(2))
        self.matrix = nn.Parameter(torch.zeros(8,2)) if dynamic else None
        if dynamic:
            self.register_buffer('count',torch.zeros(()))
            self.register_buffer('center',torch.zeros(8))
            self.register_buffer('ss',torch.zeros(8))

    @torch.no_grad()
    def observe_features(self, x):
        new_count = self.count + len(x)
        delta = x.mean(0) - self.center
        self.ss.add_((x-x.mean(0)).square().sum(0) + delta.square()*self.count*len(x)/new_count)
        self.center.add_(delta*len(x)/new_count)
        self.count.copy_(new_count)

    def forward(self,x):
        if self.matrix is None:
            adjustment = self.bias.new_zeros((len(x),2))
        else:
            scale = (self.ss/self.count.clamp_min(1)).sqrt().clamp_min(.01)
            adjustment = ((x-self.center)/scale) @ self.matrix
        aux = bounded_score(self.bias+adjustment,.50)
        return torch.cat((aux.new_ones((len(aux),1)),aux),1), adjustment


def make_heads(sizes, names=None):
    return nn.ModuleList([nn.ModuleDict({m:OnlineRule(m=='attention') for m in (names or NAMES)}) for _ in sizes])


class ParallelViews:
    """Three independent trainable branches inside one forward and one optimizer step."""
    def __init__(self,model):
        self.model = model
        self.pool = ThreadPoolExecutor(max_workers=3)
        for i,v in enumerate(VIEWS[1:],1):
            branch = model.branches[v]
            branch.visual_encoder = deepcopy(branch.visual_encoder)
            branch.to(torch.device('cuda',i))

    def __call__(self,inputs,all_seen):
        grad, infer = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
        amp, dtype = torch.is_autocast_enabled(), torch.get_autocast_gpu_dtype()
        def one(i,v):
            device=torch.device('cuda',i)
            branch=self.model.branches[v]
            with torch.cuda.device(device), torch.inference_mode(infer), torch.set_grad_enabled(grad), torch.autocast('cuda',enabled=amp,dtype=dtype):
                if v=='full':
                    result=branch.lane_logits(inputs['full'],all_seen)
                else:
                    local={k:inputs[k].to(device) for k in ('evidence_full','evidence_face','evidence_person','evidence_face_reliable')}
                    local['full']=inputs[v].to(device)
                    result=branch.head(branch.encode_lanes(local,all_seen))
                return result.to('cuda:0')
        futures=[self.pool.submit(one,i,v) for i,v in enumerate(VIEWS)]
        return {v:f.result() for v,f in zip(VIEWS,futures)}
