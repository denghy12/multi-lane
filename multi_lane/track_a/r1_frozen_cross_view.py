"""Task-private cross-view receivers inside the frozen visual token stream.

Only the receiving stream retains input gradients. The CLIP weights and the
two sending streams remain frozen. Old task modules never change.
"""
from pathlib import Path
import math
import hashlib
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F

from .r1_crossvit import CLSAgent, R1Receiver, VIEWS, restore_rng

MODES = ('image_cls', 'patch')


class FrozenCrossAgent(nn.Module):
    def __init__(self, width, dim=64, heads=4, mode='image_cls', cap=.05):
        super().__init__()
        if mode not in MODES or dim % heads or not 0 < cap <= 1:
            raise ValueError('Invalid frozen cross-view configuration')
        self.mode, self.dim, self.heads, self.cap = mode, dim, heads, cap
        self.types = nn.Parameter(torch.randn(2, width) * .02)
        self.q = nn.Linear(width, dim, bias=False)
        self.k = nn.Linear(width, dim, bias=False)
        self.v = nn.Linear(width, dim, bias=False)
        self.out = nn.Linear(dim, width, bias=False)
        nn.init.zeros_(self.out.weight)
        self.diagnostic_enabled = False
        self.last_diagnostic = None

    def forward(self, tokens, memories, masks, *, return_full_relation=False, detach_relation=False,
                spatial_relation=False):
        """Optionally return a differentiable relation to the first (Full) sender."""

        with torch.autocast(device_type=tokens.device.type, enabled=False):
            own = tokens.float()
            cls = F.layer_norm(own[:, :1], (own.shape[-1],))
            query = cls if self.mode == 'image_cls' else F.layer_norm(own[:, 1:], (own.shape[-1],))
            sources = [F.layer_norm(m.detach().float() + self.types[i], (m.shape[-1],))
                       for i, m in enumerate(memories)]
            memory = torch.cat([cls, *sources], 1)
            batch, head_width = len(own), self.dim // self.heads
            def split(value):
                return value.reshape(batch, -1, self.heads, head_width).transpose(1, 2)
            raw_q, raw_k = split(self.q(query)), split(self.k(memory))
            q = F.layer_norm(raw_q, (head_width,))
            k = F.layer_norm(raw_k, (head_width,))
            v = split(self.v(memory))
            valid = torch.cat([torch.ones(batch, 1, dtype=torch.bool, device=own.device),
                *[mask[:, None].expand(-1, src.shape[1]) for mask, src in zip(masks, sources)]], 1)
            scores = (q @ k.transpose(-2, -1)) * head_width ** -.5
            attention = scores.masked_fill(~valid[:, None, None], float('-inf')).softmax(-1)
            if return_full_relation:
                # Full is always the first sender of a Person/Face receiver.
                # Condition on Full patches to measure alignment separately
                # from Full's mass relative to the other memory sources.
                with torch.set_grad_enabled(torch.is_grad_enabled() and not detach_relation):
                    full = slice(1, 1 + sources[0].shape[1])
                    full_scores = scores[..., full]
                    within_full = full_scores.softmax(-1)
                    entropy = -(within_full * within_full.clamp_min(1e-30).log()).sum(-1)
                    concentration = 1.0 - entropy / math.log(max(sources[0].shape[1], 2))
                    key_alignment = F.cosine_similarity(q, within_full @ k[:, :, full], dim=-1, eps=1e-6)
                    value_alignment = F.cosine_similarity(
                        split(self.v(query)), within_full @ v[:, :, full], dim=-1, eps=1e-6)
                    per_patch = (attention[..., full].sum(-1), concentration, key_alignment, value_alignment)
                    reduction = 1 if spatial_relation else (1, 2)
                    relation = torch.stack([item.mean(dim=reduction) for item in per_patch], dim=-1)
            context = (attention @ v).transpose(1, 2).reshape(batch, -1, self.dim)
            raw = self.out(context)
            reference = own[:, :1].detach().norm(dim=(1, 2)).clamp_min(1e-8)
            raw_norm = raw.norm(dim=(1, 2))
            gain = (self.cap * reference / raw_norm.clamp_min(1e-8)).clamp(max=1)
            bounded = raw * gain[:, None, None]
            delta = (torch.cat([bounded, torch.zeros_like(own[:, 1:])], 1)
                     if self.mode == 'image_cls' else torch.cat([torch.zeros_like(own[:, :1]), bounded], 1))
            if self.diagnostic_enabled:
                with torch.no_grad():
                    masses, offset = [], 0
                    for size in [1, *[s.shape[1] for s in sources]]:
                        masses.append(float(attention[..., offset:offset+size].sum(-1).mean()))
                        offset += size
                    token_ratio = delta.norm(dim=-1) / own.detach().norm(dim=-1).clamp_min(1e-8)
                    self.last_diagnostic = dict(
                        query_count=query.shape[1], memory_count=memory.shape[1], source_masses=masses,
                        projected_q_norm=float(raw_q.norm(dim=-1).mean()),
                        projected_k_norm=float(raw_k.norm(dim=-1).mean()),
                        normalized_q_norm=float(q.norm(dim=-1).mean()),
                        normalized_k_norm=float(k.norm(dim=-1).mean()),
                        score_range=float((scores.max(-1).values-scores.min(-1).values).mean()),
                        attention_entropy=float(-(attention*attention.clamp_min(1e-30).log()).sum(-1).mean()),
                        residual_to_reference=float((bounded.norm(dim=(1, 2))/reference).mean()),
                        cap_hit_fraction=float((gain < 1).float().mean()),
                        sequence_relative_change=float((delta.norm(dim=(1, 2))/own.detach().norm(dim=(1, 2)).clamp_min(1e-8)).mean()),
                        max_token_relative_change=float(token_ratio.max()),
                        mean_token_relative_change=float(token_ratio.mean()))
        updated = tokens + delta.to(tokens.dtype)
        return (updated, relation) if return_full_relation else updated


class FrozenR1Receiver(R1Receiver):
    def __init__(self, *args, frozen_cross_mode='image_cls', frozen_cross_cap=.05,
                 frozen_cross_second_layer=None, frozen_cross_sharing='shared',
                 task_pool_layer=None, task_pool_source_layer=None, task_pool_cap=None,
                 frozen_patch_enabled=True, recovery_source=None, checkpoint_visual=False,
                 frozen_cross_evidence='all', **kwargs):
        if frozen_cross_evidence not in ('all', 'full'):
            raise ValueError('Frozen evidence must be all views or Full only')
        self.checkpoint_visual = checkpoint_visual
        self.frozen_cross_evidence = frozen_cross_evidence
        if kwargs.get('r1_view') not in ('person', 'face'):
            raise ValueError('Full is protected; only Person and Face may receive')
        if kwargs.get('r1_sender_root') is not None or kwargs.get('r1_query_mode', 'cls') != 'cls':
            raise ValueError('Frozen receivers only read frozen spatial evidence')
        kwargs['r1_kind'] = 'native'
        super().__init__(*args, **kwargs)
        if self.r1_layer >= len(self.visual_encoder.transformer.resblocks) - 1:
            raise ValueError('A later Summarize block is required after visual injection')
        if frozen_cross_sharing not in ('shared', 'independent'):
            raise ValueError('Unknown cross-view parameter sharing')
        if frozen_cross_second_layer is not None:
            if (frozen_cross_mode != 'patch' or not self.r1_layer < frozen_cross_second_layer
                    < len(self.visual_encoder.transformer.resblocks) - 1):
                raise ValueError('Two distinct ordered patch sites must precede a later Summarize block')
        elif frozen_cross_sharing == 'independent':
            raise ValueError('Independent site parameters require two sites')
        block_count = len(self.visual_encoder.transformer.resblocks)
        if task_pool_layer is None:
            if not frozen_patch_enabled or task_pool_source_layer is not None or task_pool_cap is not None:
                raise ValueError('Pool settings require a Task Pool site')
        elif (frozen_cross_mode != 'patch' or frozen_cross_second_layer is not None
              or not 0 <= task_pool_layer < block_count):
            raise ValueError('Task Pool requires patch mode and at most one frozen patch site')
        if task_pool_source_layer is None:
            task_pool_source_layer = task_pool_layer
        if task_pool_layer is not None and not 0 <= task_pool_source_layer <= task_pool_layer:
            raise ValueError('Pool sender depth must precede or match the Task Pool block')
        self.frozen_cross_mode, self.frozen_cross_cap = frozen_cross_mode, frozen_cross_cap
        self.frozen_cross_layers = ((self.r1_layer,) if frozen_cross_second_layer is None
                                    else (self.r1_layer, frozen_cross_second_layer))
        if not frozen_patch_enabled:
            self.frozen_cross_layers = ()
        self.frozen_cross_sharing = frozen_cross_sharing
        self.frozen_cross_active_layers = self.frozen_cross_layers
        self.task_pool_layer = task_pool_layer
        self.task_pool_source_layer = task_pool_source_layer
        self.task_pool_enabled = task_pool_layer is not None
        self.r1_kind = 'attention'
        self.recovery_source = Path(recovery_source) if recovery_source else None
        def new_agent():
            return FrozenCrossAgent(self.width, kwargs.get('r1_dim', 64), kwargs.get('r1_heads', 4),
                                    frozen_cross_mode, frozen_cross_cap / len(self.frozen_cross_layers))
        if self.frozen_cross_layers:
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                torch.manual_seed(20261105)
                first = [new_agent() for _ in self.task_sizes]
                if frozen_cross_sharing == 'shared':
                    self.r1_bank.extend(first)
                else:
                    self.r1_bank.extend(nn.ModuleList((agent, new_agent())) for agent in first)
        if task_pool_layer is not None:
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                torch.manual_seed(20261102)
                pools = [CLSAgent(self.width, kwargs.get('r1_dim', 64), kwargs.get('r1_heads', 4),
                                  pool=True, pool_cap=task_pool_cap) for _ in self.task_sizes]
            if self.frozen_cross_layers:
                self.r1_bank = nn.ModuleList(nn.ModuleList((patch, pool))
                                             for patch, pool in zip(self.r1_bank, pools))
            else:
                self.r1_bank.extend(pools)

    def task_pool_agent(self, task):
        task_bank = self.r1_bank[task]
        return task_bank[1] if self.frozen_cross_layers else task_bank

    def _apply_task_pool(self, lane, task, memories, masks):
        cls = self.task_pool_agent(task)(lane[:, :1], memories[self.task_pool_source_layer], masks)
        return torch.cat((cls, lane[:, 1:]), dim=1)

    def cross_agent(self, task, layer):
        task_bank = self.r1_bank[task]
        if self.task_pool_layer is not None:
            return task_bank[0]
        if self.frozen_cross_sharing == 'shared':
            return task_bank
        return task_bank[self.frozen_cross_layers.index(layer)]

    def _load_external(self, path, task, training=False):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['task'] != task:
            raise ValueError('External recovery task differs')
        original, current = saved['config'], self.r1_config
        allowed = {'git', 'r1_fixed_loss_scale', 'r1_loss_scale_growth_interval', 'r1_recovery_source'}
        changed = [k for k in original.keys() | current.keys()
                   if k not in allowed and original.get(k) != current.get(k)]
        if changed:
            raise ValueError(f'External recovery recipe changed: {changed}')
        history = saved['training']['history'] if training else saved['history']
        if any(r['skipped_optimizer_steps'] for r in history):
            raise ValueError('External recovery contains skipped updates')
        if training and (saved['training']['next_epoch'] != 18
                         or saved['training']['completed_task_updates'] != 2808):
            raise ValueError('Only the complete task3 epoch18 boundary is allowed')
        missing = self.load_state_dict(saved['model'], strict=False)
        if missing.unexpected_keys or any(not n.startswith('visual_encoder.') for n in missing.missing_keys):
            raise ValueError('Incomplete external state')
        self.restore_task(task)
        if training:
            from .runner import build_optimizer_groups
            _, _, groups = build_optimizer_groups(self, 0., adapter_learning_rate=current['adapter_learning_rate'])
            names = {id(p):n for n,p in self.named_parameters()}
            actual = [[names[id(p)] for p in group['params']] for group in groups]
            if actual != saved['training']['optimizer_parameter_names']:
                raise ValueError('Optimizer parameter ordering changed')
            self.r1_resume = saved['training']
        restore_rng(saved['rng'])
        if self.r1_root:
            from .r1_crossvit_experiment import write
            write(self.r1_root/f'external_task{task}_provenance.json', dict(
                source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_config=original, numerical_policy_only_change=True, epoch18=training))
        return saved

    def restore_completed_task(self, task):
        own = super().restore_completed_task(task)
        if own is not None:
            return own
        if self.recovery_source is not None and task < 3:
            return self._load_external(self.recovery_source/'task_recovery'/f'task{task}.pth', task)
        return None

    def activate_task(self, task):
        super().activate_task(task)
        if self.recovery_source is not None and task == 3 and self.r1_resume is None:
            self._load_external(self.recovery_source/'epoch_recovery/task3/epoch18.pth', task, True)

    def save_training_epoch(self, task, epoch, history, optimizer, scheduler, scaler, updates):
        history[-1]['cross_view_last_gradient_norms'] = {
            n: None if p.grad is None else float(p.grad.float().norm())
            for n, p in self.r1_bank[task].named_parameters()}
        if torch.cuda.is_available():
            history[-1]['cuda_peak_allocated_mib'] = torch.cuda.max_memory_allocated()/1024**2
            history[-1]['cuda_peak_reserved_mib'] = torch.cuda.max_memory_reserved()/1024**2
        super().save_training_epoch(task, epoch, history, optimizer, scheduler, scaler, updates)

    @torch.no_grad()
    def _sender_patches(self, image, blocks, sites):
        source = self._visual_tokens(image)
        patches = {}
        for layer, block in enumerate(blocks[:max(sites) + 1]):
            source = block(source.permute(1, 0, 2)).permute(1, 0, 2)
            if layer in sites:
                patches[layer] = source[:, 1:].detach()
        return patches

    def encode_lanes(self, images, all_seen_lanes, *, full_relations=None, full_sender_cache=None,
                     summary_layer=None, pooled_summaries=None, summary_tokens=None, detach_relation=False,
                     selector_weight_relation=False, task10_probe=None, global_full_relations=None,
                     final_tokens=None, task_final_tokens=None):
        own = images['full'] if isinstance(images, dict) else images
        if selector_weight_relation and full_relations is None:
            raise ValueError('A relation output is required for task-weighted pooling')
        if full_relations is not None and (
                not self.r1_enabled or self.frozen_cross_mode != 'patch'
                or self.frozen_cross_active_layers != (self.r1_layer,)):
            raise ValueError('Full relation readout requires an active single patch site')
        if not self.r1_enabled:
            return super().encode_lanes(own, all_seen_lanes, summary_layer=summary_layer,
                                        pooled_summaries=pooled_summaries, summary_tokens=summary_tokens,
                                        final_tokens=final_tokens, task_final_tokens=task_final_tokens)
        if (final_tokens is not None or task_final_tokens is not None) and (self.training or torch.is_grad_enabled()
                                         or len(self.frozen_cross_active_layers) != 1):
            raise ValueError('Final token capture requires frozen single-site inference')
        if not isinstance(images, dict):
            raise ValueError('Cross-view evidence is required')
        lanes = self._lane_ids(all_seen_lanes)
        blocks = list(self.visual_encoder.transformer.resblocks)
        sites = self.frozen_cross_active_layers
        pool_site = self.task_pool_layer if self.task_pool_enabled else None
        evidence_sites = set(sites)
        if pool_site is not None:
            evidence_sites.add(self.task_pool_source_layer)
        if not evidence_sites or any(site not in self.frozen_cross_layers for site in sites):
            raise ValueError('Use the receiver switch to disable all sites')
        memories = {site: [] for site in evidence_sites}
        masks = []
        with torch.no_grad():
            for view in VIEWS:
                if view == self.r1_view:
                    continue
                if view == 'full' and full_sender_cache is not None:
                    if not evidence_sites.issubset(full_sender_cache):
                        full_sender_cache.update(self._sender_patches(
                            images['evidence_full'], blocks, evidence_sites))
                    patches = full_sender_cache
                else:
                    patches = self._sender_patches(images['evidence_' + view], blocks, evidence_sites)
                for site in evidence_sites:
                    memories[site].append(patches[site])
                valid = (images['evidence_face_reliable'].bool() if view == 'face'
                         else torch.ones(len(own), dtype=torch.bool, device=own.device))
                if self.frozen_cross_evidence == 'full' and view != 'full':
                    valid = torch.zeros_like(valid)
                masks.append(valid)
            tokens = self._visual_tokens(own)
        if self.adapter_bank is not None:
            self.adapter_bank.reset_auxiliary_metrics()
        state = self._initial_lane_tokens(len(own), lanes)
        prefix_end = self.r1_layer if sites else len(blocks) - 1
        for layer, block in enumerate(blocks[:prefix_end+1]):
            state = self._lane_block(block, tokens, state, lanes, layer,
                                     pooled_summaries=pooled_summaries if layer == summary_layer else None,
                                     summary_tokens=summary_tokens if layer == summary_layer else None)
            with torch.no_grad():
                tokens = block(tokens.permute(1, 0, 2)).permute(1, 0, 2)
            if layer == pool_site:
                state = torch.stack([
                    self._apply_task_pool(state[i], task, memories, masks)
                    for i, task in enumerate(lanes)
                ])
        # `tokens` is a shared read-only prefix, never overwritten in place.
        outputs = []
        for i, task in enumerate(lanes):
            stream = tokens
            if self.r1_layer in sites:
                agent = self.cross_agent(task, self.r1_layer)
                if full_relations is None:
                    stream = agent(stream, memories[self.r1_layer], masks)
                else:
                    stream, full_relations[task] = agent(
                        stream, memories[self.r1_layer], masks, return_full_relation=True,
                        detach_relation=detach_relation, spatial_relation=selector_weight_relation)
                    if global_full_relations is not None:
                        value = full_relations[task].detach()
                        global_full_relations[task] = value.mean(1) if selector_weight_relation else value
            lane = state[i:i+1]
            spatial_weights = {}
            for layer in range(prefix_end+1, len(blocks)):
                block = blocks[layer]
                input_lane = lane
                lane = self._lane_block(block, stream, input_lane, [task], layer,
                                        preserve_image_gradient=True,
                                        pooled_summaries=pooled_summaries if layer == summary_layer else None,
                                        summary_tokens=summary_tokens if layer == summary_layer else None,
                                        selector_spatial_weights=spatial_weights if selector_weight_relation
                                        and layer == self.r1_layer + 1 else None)
                if task10_probe is not None and task == self.current_task_id and layer == 9:
                    if self.r1_layer != 8 or sites != (8,):
                        raise ValueError('Probe requires a single Frozen9 exchange')
                    # tokens is exactly the native image stream before Frozen9 cross-view injection.
                    # Keep the normal on-path in lane for blocks 11-12. Only replay block 10 off-path.
                    off = self._lane_block(block, tokens, input_lane, [task], layer,
                                           preserve_image_gradient=True)
                    task10_probe['content'] = lane[0, :, 0].detach()
                    task10_probe['delta'] = lane[0, :, 0].float() - off[0, :, 0].float()
                if task in spatial_weights:
                    with torch.no_grad(), torch.autocast(device_type=stream.device.type, enabled=False):
                        full_relations[task] = (
                            full_relations[task] * spatial_weights.pop(task).unsqueeze(-1)
                        ).sum(dim=1)
                # The last visual block has no later Task Forward reader.
                if len(self.frozen_cross_layers) == 1 or layer < len(blocks) - 1:
                    if self.checkpoint_visual and self.training and torch.is_grad_enabled():
                        # The early site has six downstream blocks. The non-reentrant
                        # implementation supports the two parameter-specific backwards.
                        stream = checkpoint(block, stream.permute(1, 0, 2),
                                            use_reentrant=False).permute(1, 0, 2)
                    else:
                        stream = block(stream.permute(1, 0, 2)).permute(1, 0, 2)
                if layer in sites:
                    stream = self.cross_agent(task, layer)(stream, memories[layer], masks)
                if layer == pool_site:
                    lane = self._apply_task_pool(lane[0], task, memories, masks).unsqueeze(0)
            if final_tokens is not None and task == self.current_task_id:
                final_tokens['patch'] = stream[:, 1:].detach()
            if task_final_tokens is not None:
                task_final_tokens[task] = dict(patch=stream[:, 1:].detach())
            outputs.append(lane)
        state = self.visual_encoder.ln_post(torch.cat(outputs, 0))
        if self.visual_encoder.proj is not None:
            state = state @ self.visual_encoder.proj
        features = F.normalize(state[:, :, 0].permute(1, 0, 2).float(), dim=-1)
        if final_tokens is not None:
            final_tokens['cls'] = features[:, lanes.index(self.current_task_id)].detach()
        if task_final_tokens is not None:
            for index, task in enumerate(lanes):
                task_final_tokens[task]['cls'] = features[:, index].detach()
        return features
