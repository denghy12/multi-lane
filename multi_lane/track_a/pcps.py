"""Single-block person-conditioned scene retrieval and matched controls."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

LAYER = 9
FULL = ('full', 'constant', 'body_only', 'late')
LOCAL = ('person', 'face')


class Offset(nn.Module):
    def __init__(self, width=768, rank=32):
        super().__init__()
        self.cond = nn.Linear(1025, rank)
        self.down = nn.Linear(width, rank)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, selector, crops, reliable, control='full'):
        b, f = crops.detach().unbind(1)
        m = reliable.reshape(-1, 1).bool()
        if control == 'body_only':
            m = torch.zeros_like(m)
        b = F.layer_norm(b, (512,))
        f = F.layer_norm(f.masked_fill(~m, 0.), (512,))
        inputs = torch.cat([b, f.masked_fill(~m, 0.), m.to(b)], dim=1)
        if control == 'constant':
            inputs = torch.ones_like(inputs)
        c = F.gelu(self.cond(inputs))
        return self.up(self.down(selector).tanh() * c[:, None, :])


class VisualBank(nn.Module):
    """Disjoint supervised paths. Only the frozen scene activations are shared."""
    def __init__(self, base):
        super().__init__()
        self.branches = base.branches
        self.gates = nn.ModuleList()
        self.task_sizes = base.task_sizes
        initial = self.branches['full']
        tower = initial.visual_encoder
        assert initial.width == 768 and initial.num_selectors == 10
        for name in FULL[1:]:
            self.branches[name] = copy.deepcopy(initial, {id(tower): tower})
        for name in FULL:
            branch = self.branches[name]
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(1701)
                branch.pcps = nn.ModuleList(Offset() for _ in self.task_sizes).to(initial.selectors.device)
                branch.pcps.requires_grad_(False)
        assert all(m.visual_encoder is tower and not m.r1_bank for m in self.branches.values())

    @property
    def current_task_id(self):
        return self.branches['full'].current_task_id

    def _switch(self, task, restore):
        for name, branch in self.branches.items():
            (branch.restore_task if restore else branch.activate_task)(task)
            if name in FULL:
                branch.pcps.requires_grad_(False)
                branch.pcps[task].requires_grad_(True)

    def activate_task(self, task):
        self._switch(task, False)

    def restore_task(self, task):
        self._switch(task, True)

    def scene(self, image, crops, mask, lanes, variants=FULL, zero=False, trace=None):
        base = self.branches['full']
        tower = base.visual_encoder
        tokens = base._visual_tokens(image)
        states = {}
        for name in variants:
            path = self.branches[name]
            path.adapter_bank.reset_auxiliary_metrics()
            states[name] = path._initial_lane_tokens(len(image), lanes)
        for layer, block in enumerate(tower.transformer.resblocks):
            for name in variants:
                path, s = self.branches[name], states[name]
                delta = None
                if layer == LAYER and name != 'late' and not zero:
                    selectors = block.ln_1(s)[:, :, 1:]
                    delta = torch.stack([path.pcps[t](selectors[i], crops, mask, name)
                                         for i, t in enumerate(lanes)])
                    if trace is not None and name == 'full':
                        trace['relative_offset'] = (delta.float().norm(dim=-1) /
                            selectors.float().norm(dim=-1).clamp_min(1e-9)).detach()
                probe = trace if name == 'full' and layer == LAYER else None
                states[name] = path._lane_block(block, tokens, s, lanes, layer,
                                                query_delta=delta, pcps_probe=probe)
            # No later task block consumes the last frozen image output.
            if layer + 1 < len(tower.transformer.resblocks):
                with torch.no_grad():
                    tokens = block(tokens.permute(1, 0, 2)).permute(1, 0, 2)
        result = {}
        for name, state in states.items():
            cls = state[:, :, :1]
            if name == 'late' and not zero:
                norm = tower.ln_post(cls)
                cls = cls + torch.stack([self.branches[name].pcps[t](norm[i], crops, mask, name)
                                         for i, t in enumerate(lanes)]).to(cls)
            # Preserve the native GEMM shape at the shared frozen projection.
            output = tower.ln_post(torch.cat([cls, state[:, :, 1:]], dim=2)) @ tower.proj
            result[name] = F.normalize(output[:, :, 0].permute(1, 0, 2).float(), dim=-1)
        return result

    def encode(self, batch, all_seen=False):
        lanes = self.branches['full']._lane_ids(all_seen)
        result = self.scene(batch['full'], batch['condition'], batch['evidence_face_reliable'], lanes)
        for name in LOCAL:
            result[name] = self.branches[name].encode_lanes(batch[name], all_seen)
        return result

    def forward(self, batch, *, sample_branch_only, independent_branches):
        assert sample_branch_only and independent_branches
        z = self.encode(batch)
        return {'all_columns': {name: self.branches[name].head(value)[:, -1]
                                for name, value in z.items()}}

