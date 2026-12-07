"""Score all eight frozen task heads and test how much matching a gate to its image helps."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic import d9_unrestricted_gate_model as model
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import face_patterns, gate_groups
from scripts.emotic.d9_cls_anchor_eval import score_native_cls, per_image_bce
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


CACHE = Path('../multi-lane-main-d9-cls-gate-eight') / eight.capture.OUT
FIXED_METHOD = {'equal': 'fixed_equal', 'full_one': 'fixed_full_one'}
REPEATS = 20


def validation_identity(out, source, phase, variant='equal'):
    files = ['val_metrics.json', 'val_final_gates.npz', 'val_swap_predictions.npz']
    for task in eight.TASKS:
        files.extend([f'task{task}.json', f'task{task}.pt', f'val_predictions/task{task}.npz'])
    code = (Path(__file__), Path(model.__file__), Path(eight.__file__), Path(eight.base_gate.__file__),
            Path(__file__).with_name('d9_unrestricted_equal_gate.py'))
    return dict(phase=phase, variant=variant, files={name: sha256_file(out / name) for name in files},
                code_sha256={path.name: sha256_file(path) for path in code},
                source_seal_sha256=sha256_file(source / 'validation_seal.json'))


def donor_assignments(stage):
    # Same complete-roster Face mask pattern, same donor image across every task head.
    index = np.arange(len(stage.image_ids))
    donors = np.tile(index, (REPEATS, 1))
    rng = np.random.default_rng(1)
    groups = gate_groups(face_patterns(stage))
    for assignment in donors:
        for group in groups:
            cycle = rng.permutation(group)
            assignment[cycle] = np.roll(cycle, 1)
        np.testing.assert_array_equal(np.sort(assignment), index)
    movable = sum(len(group) for group in groups)
    np.testing.assert_array_equal((donors != index).sum(1), np.full(REPEATS, movable))
    return donors, movable


def summarize_weights(stage, gates):
    # Average dimensions before computing between-image dispersion; also retain the converse statistic.
    weights = gates.mean(2)
    scored = gates[stage.inverse].clone()
    scored[~stage.reliable, 2] = 0
    scored /= scored.sum(1, keepdim=True)
    by_image = gates.new_zeros((len(weights), 3)).index_add_(0, stage.inverse, scored.mean(2))
    by_image /= torch.bincount(stage.inverse, minlength=len(weights)).unsqueeze(-1)
    report = dict(base_mean=weights.mean(0).tolist(), image_sd=weights.std(0, unbiased=False).tolist(),
                  image_p05_p50_p95=torch.quantile(weights, weights.new_tensor([.05, .5, .95]), dim=0).tolist(),
                  per_dimension_image_sd=gates.std(0, unbiased=False).mean(1).tolist(),
                  effective_image_mean=by_image.mean(0).tolist(), effective_person_mean=scored.mean((0, 2)).tolist(),
                  full_outside_old_cap=float(((gates[:, 0] < .64 / (.64 + .36 * np.exp(.25)))
                                              | (gates[:, 0] > .64 / (.64 + .36 * np.exp(-.25)))).double().mean()),
                  dominant_over_90=float((gates.amax(dim=1) > .9).double().mean()))
    return report, weights.numpy(), by_image.numpy()


def check_probabilities(weights):
    if not weights.isfinite().all() or (weights < 0).any():
        raise ValueError('Expected finite nonnegative fusion weights')
    totals = weights.sum(dim=-2)
    torch.testing.assert_close(totals, torch.ones_like(totals), rtol=0, atol=1e-9)


@torch.inference_mode()
def evaluate(out, phase, split, variant='equal'):
    if split not in ('val', 'test') or phase not in ('smoke', 'formal'):
        raise ValueError(f'Unexpected evaluation request {phase}/{split}')
    if variant not in FIXED_METHOD:
        raise ValueError(f'Unknown gate variant: {variant}')
    methods = (FIXED_METHOD[variant], 'train_mean', 'image_channel')
    out = Path(out)
    source = CACHE / phase
    smoke = phase == 'smoke'
    final_task = eight.capture.LAST_TASK
    lock = out / 'validation_seal.json'
    if split == 'test' or lock.exists():
        sealed = read(lock)
        # Legacy equal seals did not record a variant. Keep every artifact and code digest check.
        sealed.setdefault('variant', 'equal')
        if sealed != validation_identity(out, source, phase, variant):
            raise ValueError('Validation seal or an input changed after fitting')
        if split == 'val':
            return read(out / 'val_metrics.json')['aggregate']
    source_lock = sha256_file(source / 'validation_seal.json')
    capture, final = eight.read_capture(source, split, final_task, smoke, source_lock if split == 'test' else None)
    checkpoint = eight.checkpoint_state(capture.identity)
    donors, movable = donor_assignments(final)
    repeated, details, image_weights, effective_weights, prior_scores = [], [], [], [], []
    scores = {name: [] for name in methods}
    for task in eight.TASKS:
        meta = read(out / f'task{task}.json')
        if meta['task'] != task or meta['phase'] != phase or meta.get('variant', 'equal') != variant:
            raise ValueError(f'Mismatched fit metadata for task {task}')
        path = out / f'task{task}.pt'
        require_digest(path, meta['model_sha256'])
        fit = torch.load(path, map_location='cpu', weights_only=True)
        weights, biases = eight.head_rows(checkpoint, task)
        fitted = model.build(weights, biases, variant=variant)
        fitted.load_state_dict(fit['state'])
        torch.testing.assert_close(fitted.head_weights, weights.double(), rtol=0, atol=0)
        torch.testing.assert_close(fitted.head_biases, biases.double(), rtol=0, atol=0)
        fitted.eval()
        stage = replace(final, cls=final.cls[:, task])
        prepared = fitted.prepare(stage)
        own_scores, gates = fitted.forward_prepared(prepared)
        check_probabilities(gates)
        mean = fit['mean_gate']
        if tuple(mean.shape) != (3, 512):
            raise ValueError('Expected TRAIN mean weight per view and dimension')
        check_probabilities(mean)
        mean_scores, _ = fitted.forward_prepared(prepared, mean.expand_as(gates))
        # Independently specify the fixed logits instead of copying the loaded model's learned gate.
        start = gates.new_tensor([float(variant == 'full_one'), 0., 0.]).softmax(dim=0)
        fixed_scores, _ = fitted.forward_prepared(prepared, start.view(1, 3, 1).expand_as(gates))
        scored = SimpleNamespace(cls=stage.cls[stage.score_rows], roster_reliable=stage.reliable)
        prior, branches = score_native_cls(scored, (weights, biases))
        # Native-logit reference includes e:1:1 (or 1:1:1) before each person's Face mask.
        full = np.e if variant == 'full_one' else 1.
        two_views = full * branches[:, 0] + branches[:, 1]
        fixed_reference = torch.where(stage.reliable[:, None], (two_views + branches[:, 2]) / (full + 2),
                                      two_views / (full + 1))
        torch.testing.assert_close(fixed_reference, fixed_scores, rtol=0, atol=1e-9)
        prior_scores.append(prior)
        for name, value in zip(methods, (fixed_scores, mean_scores, own_scores)):
            scores[name].append(value)
        summary, base, effective = summarize_weights(stage, gates)
        details.append(dict(task=task, **summary))
        image_weights.append(base)
        effective_weights.append(effective)
        repeated.append(torch.stack([fitted.forward_prepared(prepared, gates[donor])[0].float()
                                     for donor in donors]))
    scores = {name: torch.cat(values, 1) for name, values in scores.items()}
    historical = torch.cat(prior_scores, 1)
    swap = torch.cat(repeated, -1).numpy()
    swap_map = batch_map(swap, final.targets.numpy())
    swap_bce = [float(per_image_bce(final, torch.from_numpy(z)).mean()) for z in swap]
    save_npz(out / f'{split}_swap_predictions.npz', donor_indices=donors, sample_ids=final.sample_ids,
             image_ids=final.image_ids, swapped=swap)
    save_npz(out / f'{split}_final_gates.npz', image_ids=final.image_ids, roster_people=final.counts,
             base_head_image_view=np.stack(image_weights), effective_head_image_view=np.stack(effective_weights))
    final_index = {person: row for row, person in enumerate(final.sample_ids)}
    stages = []
    for task in eight.TASKS:
        native, identity = eight.capture.read_native(split, task)
        train = read(out / f'task{task}.json')['train_identity']
        for key in ('source', 'source_path', 'config_sha256', 'roles_sha256', 'checkpoint_sha256'):
            if train[key] != identity[key]:
                raise ValueError(f'Task {task}: {key} differs between training and scoring')
        _, stage = eight.select_stage(capture, native, split, smoke)
        rows = torch.tensor([final_index[person] for person in stage.sample_ids])
        width = sum(TASK_SIZES[:task + 1])
        torch.testing.assert_close(stage.targets, final.targets[rows, :width], rtol=0, atol=0)
        np.testing.assert_array_equal(final.image_ids[final.inverse[rows]], stage.image_ids[stage.inverse])
        with np.load(source / f'{split}_predictions/task{task}.npz') as archived:
            for key, actual in (('sample_ids', stage.sample_ids), ('image_ids', stage.image_ids),
                                ('labels', stage.targets), ('inverse', stage.inverse), ('reliable', stage.reliable)):
                np.testing.assert_array_equal(archived[key], actual)
            np.testing.assert_allclose(archived['fixed_anchor'], historical[rows, :width], rtol=0, atol=1e-9)
        metrics, arrays = {}, {}
        for name in methods:
            current = scores[name][rows, :width]
            metrics[name] = eight.prefix_metrics(stage, current)
            arrays[name] = current.numpy()
        save_npz(out / f'{split}_predictions/task{task}.npz', sample_ids=stage.sample_ids, image_ids=stage.image_ids,
                 reliable=stage.reliable.numpy(), inverse=stage.inverse.numpy(), labels=stage.targets.numpy(), **arrays)
        stages.append(dict(task=task, images=len(stage.image_ids), people=len(stage.sample_ids),
                           prefix_width=width, metrics=metrics))
    aggregate = {name: dict(final_mAP=stages[-1]['metrics'][name]['mAP'],
                            final_image_bce=stages[-1]['metrics'][name]['image_bce'],
                            average_mAP=float(np.mean([r['metrics'][name]['mAP'] for r in stages]))) for name in methods}
    swap_report = dict(repeats=REPEATS, movable_images=movable, mean_mAP=float(swap_map.mean()),
                       mean_image_bce=float(np.mean(swap_bce)), per_repeat_mAP=swap_map.tolist(),
                       per_repeat_image_bce=swap_bce)
    write_json(out / f'{split}_metrics.json', dict(phase=phase, split=split, variant=variant, stages=stages,
               aggregate=aggregate, heads=details, swap=swap_report, source_seal_sha256=source_lock))
    if split == 'val':
        write_json(lock, validation_identity(out, source, phase, variant))
    print(split, aggregate, flush=True)
    return aggregate
