"""Capture the original equal-update checkpoint for each Task CLS on complete image rosters."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, set_seed, task_indices
from scripts.emotic.d9_a_eight_eval import read
from scripts.emotic.d9_cls_gate_eight_capture import FORMAL_COUNTS, LAST_TASK
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_prob_channel_capture import iter_model_originals, read_label_rows
from scripts.emotic.evaluate_d9_relation import VIEWS
from scripts.emotic.run_d9_relation_training import load_evaluation_model, read_state


@lru_cache(maxsize=3)
def full_labels(split):
    return read_label_rows(split, range(len(CLASS_ORDER)))


def _smoke_images(keys, lookup, cols, roles, split):
    # Shared evaluation cohort for every lane. TRAIN includes each available
    # combination of role and label to support the small held-out teacher fit.
    if split != 'train':
        return keys[np.linspace(0, len(keys) - 1, min(100, len(keys)), dtype=int)]
    chosen = set()
    for role in ('branch', 'fusion'):
        pool = [key for key in keys if roles[key] == role]
        size = min(len(pool), 320 if role == 'branch' else 120)
        chosen.update(pool[i] for i in np.linspace(0, len(pool)-1, size, dtype=int))
        for col in cols:
            positives = sorted({group_key(p, split) for p, (_, y) in lookup.items() if y[col]
                                and roles[group_key(p, split)] == role})
            chosen.update(positives[i] for i in np.linspace(0, len(positives)-1, min(12, len(positives)), dtype=int))
    return np.asarray(sorted(chosen))


def _lane_tensor(name, value, task):
    """Select the part used by this lane; all unpartitioned buffers remain checked."""
    if name in ('head.weight', 'head.bias'):
        return value[list(task_indices(task))]
    if name == 'selectors':
        return value[task]
    if name.startswith('prompts.'):
        return value[:, task]
    names = name.split('.')
    if names[:2] == ['adapter_bank', 'task_adapters'] and int(names[2]) != task:
        return None
    if names[0] == 'r1_bank' and int(names[1]) != task:
        return None
    return value


@lru_cache(maxsize=8)
def _checked_identity(branches, task):
    cfg = read(branches/'config.json')
    if cfg['mode'] != 'sample_holdout' or cfg['seed'] != 1 or cfg.get('smoke'):
        raise ValueError('Expected formal seed-1 sample-holdout branch weights')
    roles_path = branches/'train_image_roles.json'
    roles_sha = sha256_file(roles_path)
    eq = cfg.get('equal_updates')
    if not eq or roles_sha != eq['roles_sha256']:
        raise ValueError('Equal90 TRAIN role manifest differs from original training')
    filename = branches/'compact_checkpoints'/f'task{task}.pth'
    final = branches/'compact_checkpoints'/f'task{LAST_TASK}.pth'
    current = read_state(filename, cfg, task)['branches']
    last = read_state(final, cfg, LAST_TASK)['branches'] if task != LAST_TASK else current
    checked = 0
    for view in VIEWS:
        if set(current[view]) != set(last[view]):
            raise ValueError(f'Inconsistent checkpoint names for {view}, task {task}')
        for name, val in current[view].items():
            active = _lane_tensor(name, val, task)
            if active is not None:
                if not torch.equal(active, _lane_tensor(name, last[view][name], task)):
                    raise ValueError(f'Final checkpoint changed {view}/{name} for lane {task}')
                checked += 1
    return dict(source='equal90', task=task, source_path=str(branches),
                config_sha256=sha256_file(branches/'config.json'), roles_sha256=roles_sha,
                checkpoint_sha256=sha256_file(filename), final_checkpoint_sha256=sha256_file(final),
                final_lane_parameter_slices_checked=checked)


def capture_stage(branches, task, split, *, smoke=False, batch_size=32, workers=2):
    """Return (arrays, provenance); visible roster precedes the annotation scoring join."""
    if not 0 <= task < len(TASK_SIZES) or split not in ('train','val','test'):
        raise ValueError(f'Unknown Task or split {task}/{split}')
    torch.set_num_threads(2)
    set_seed(1, False)
    branches = Path(branches)
    identity = dict(_checked_identity(branches, task), split=split, smoke=smoke, batch_size=batch_size)
    lookup = full_labels(split)
    cols = list(task_indices(task))
    use = {p for p, (_, y) in lookup.items() if split != 'train' or y[cols].any()}
    keys = np.unique([group_key(p, split) for p in use])
    if split != 'train' and (len(keys), len(use)) != FORMAL_COUNTS[(split, LAST_TASK)]:
        raise ValueError(f'Unexpected official 26-class {split} cohort: {len(keys)} images, {len(use)} people')
    roles = read(branches/'train_image_roles.json') if split == 'train' else {}
    if split == 'train' and any(roles.get(key) not in ('branch', 'fusion') for key in keys):
        raise ValueError('Missing original-image TRAIN role')
    if smoke:
        keys = _smoke_images(keys, lookup, cols, roles, split)
        included = set(keys)
        use = {p for p in use if group_key(p, split) in included}
    model = load_evaluation_model(branches, task).requires_grad_(False).eval()
    weight, bias = (np.stack([getattr(model.branches[v].head, field).detach()[cols].cpu().numpy()
                              for v in VIEWS]) for field in ('weight','bias'))
    pieces = list(iter_model_originals(model, split, keys, batch_size, workers))
    np.testing.assert_array_equal([img['image_id'] for img in pieces], keys)
    arrays = {k: np.concatenate([img[k] for img in pieces])
              for k in ('sample_ids','cls','reliability','raw_logits')}
    ids = arrays['sample_ids']
    if len(ids) != len(set(ids.tolist())):
        raise ValueError('Duplicate visible person in live pixel forward')
    owners = np.asarray([group_key(p, split) for p in ids])
    targets = np.zeros((len(ids), len(CLASS_ORDER)), dtype=np.float32)
    rows = np.full(len(ids), -1, dtype=np.int64)
    for i, person in enumerate(ids):
        if person in lookup:
            rows[i], targets[i] = lookup[person]
    mask = np.isin(ids, list(use))
    if mask.sum() != len(use) or not mask.any():
        raise ValueError('Scored people missing from live pixel forward')
    seen = np.asarray([roles[im] == 'branch' for im in owners]) if roles else np.zeros(len(ids), dtype=bool)
    if split == 'train' and not smoke:
        grouped = read(branches/'cohorts'/f'task{task}.json')
        for role, visible in (('branch',seen),('fusion',~seen)):
            chosen = np.flatnonzero(mask & visible)
            ordered = chosen[np.argsort(rows[chosen])]
            people_sha = hashlib.sha256('\n'.join(ids[ordered].tolist()).encode()).hexdigest()
            ref = grouped[role]
            if (people_sha != ref['sample_id_sha256'] or len(chosen) != ref['people']
                    or int(arrays['reliability'][chosen].sum()) != ref['reliable_face']):
                raise ValueError(f'Official TRAIN {role} cohort differs for task {task}')
            np.testing.assert_array_equal(targets[chosen][:,cols].sum(0),ref['positives'])
    replay = np.einsum('nvd,vcd->ncv', arrays['cls'].astype(np.float64), weight.astype(np.float64)) + bias.T
    np.testing.assert_allclose(replay, arrays['raw_logits'], rtol=1e-5, atol=1e-5)
    arrays.update(head_weight=weight, head_bias=bias, image_ids=owners, row_ids=rows, targets26=targets,
                  targets=targets[:, cols], score_mask=mask, branch_seen=seen)
    identity.update(originals=len(keys), visible_people=len(ids), scored_people=int(mask.sum()),
                    raw_native_head_replay_max_abs=float(np.max(np.abs(replay - arrays['raw_logits']))))
    return arrays, identity
