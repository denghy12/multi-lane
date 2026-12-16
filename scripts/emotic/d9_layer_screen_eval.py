"""Fit a temporary Fold 0 gate and score the first three Validation prefixes only."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import read, write
from multi_lane.track_a.runner import set_seed, task_indices
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic import d9_full_train_oof_eight_capture as extract
from scripts.emotic import d9_k7_consistent_fit as corrected
from scripts.emotic.d9_a_eight_eval import require_digest
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key, pack_images
from scripts.emotic.d9_layer_screen import BASE, K7, ROOT, SITES, TASKS, input_paths, training
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_vi_strict import OLD, SOURCE

METHODS = ('full', 'person', 'face', 'fusion')


def roster(split, images):
    return OriginalImages(input_paths(), split, np.array([], dtype=str), np.array([], dtype=bool),
                          False, original_ids=images)


def replay(model, task):
    # The old capture also contains the adjacent, seen fold. Replay the first
    # original batch only for parity, never supply these pixels to gate fitting.
    path = (K7/f'capture/fold0/train/task{task}.npz' if task else
            corrected.FOLD_REPO/'output/d9_fold_count/seed1/k7/formal/capture/fold0/train.npz')
    meta = read(path.with_suffix('.json'))
    require_digest(path, meta['sha256'])
    with np.load(path) as a:
        batch = meta['identity']['batch']
        first = pack_images(a['counts'], batch)[0]
        data = roster('train', a['image_ids'][first].tolist())
        n = len(data.sample_ids)
        np.testing.assert_array_equal(data.sample_ids, a['roster_ids'][:n])
        cols = extract.lane_columns([task])
        w, b = extract.fold_heads(model, cols)
        np.testing.assert_array_equal(w.numpy(), a['head_weight'])
        np.testing.assert_array_equal(b.numpy(), a['head_bias'])
        cls, _ = extract.capture_pixels(model, data, cols, False, batch, 0)
        error = float(np.abs(cls - a['cls'][:n]).max())
        np.testing.assert_allclose(cls, a['cls'][:n], atol=1e-6, rtol=0)
        print('Base replay', task, n, 'max abs CLS error', error, flush=True)
        return dict(task=task, people=n, max_abs_cls_error=error, capture=meta['sha256'])


def train_teacher(task, data):
    path = OLD/f'teacher/task{task}.npz'
    meta = path.with_suffix('.json')
    require_digest(meta, read(OLD/f'formal/fit/task{task}.json')['teacher_seal'])
    rec = read(meta)
    require_digest(path, rec['sha256'])
    if rec['kind'] != 'align' or rec['task'] != task or rec['arm'] != 'G':
        raise ValueError('Wrong teacher')
    with np.load(path) as a:
        lookup = {p: i for i, p in enumerate(a['ids'])}
        rows = [lookup[p] for p in data.sample_ids]
        np.testing.assert_array_equal(a['face'][rows], data.face_reliable)
        if (a['slot'][rows] != 0).any():
            raise ValueError('Teacher did not hold out these people')
        return a['q'][rows], rec['sha256']


def val_teacher():
    parent = SOURCE/'formal'
    meta = parent/'val_summary.json'
    require_digest(meta, read(parent/'validation_seal.json')['files'][meta.name])
    path = parent/'val_predictions.npz'
    require_digest(path, read(meta)['prediction_sha256'])
    with np.load(path) as a:
        val = {k: a[k] for k in ('roster_ids', 'image_ids', 'row_ids', 'targets26', 'q_fixed_G')}
    data = roster('val', sorted(set(val['image_ids'])))
    ix = {p: i for i, p in enumerate(val['roster_ids'])}
    order = [ix[p] for p in data.sample_ids]
    if len(order) != len(ix) or len(ix) != len(val['roster_ids']):
        raise ValueError('Validation roster changed')
    rows = {k: v[order] for k, v in val.items()}
    np.testing.assert_array_equal(rows['image_ids'], [group_key(p, 'val') for p in data.sample_ids])
    return data, rows, read(meta)['prediction_sha256']


def prepare(data, cls, gate, q):
    owners = torch.repeat_interleave(torch.arange(len(data.rows)), torch.tensor(list(map(len, data.rows))))
    stage = SimpleNamespace(cls=torch.as_tensor(cls), roster_reliable=torch.tensor(data.face_reliable),
                            image_ids=data.names, roster_inverse=owners, inverse=owners,
                            score_rows=torch.arange(len(owners)))
    native = gate.head_weights.numpy(), gate.head_biases.numpy()
    return corrected.prepare_pair(stage, gate, native, q, 'direct_soft', .003)


def fit_gate(task, model, source, manifest, root):
    hold = manifest['folds'][0]['task_holdouts'][str(task)]
    data = roster('train', hold['holdout_images'])
    labels = {str(p): t for p, t in zip(source.sample_ids, source.targets)}
    selected = set(hold['holdout_score_ids'])
    rows = [i for i, p in enumerate(data.sample_ids) if p in selected]
    if len(rows) != len(selected) or len(data.names) != len(hold['holdout_images']):
        raise ValueError('Fold 0 membership mismatch')
    cols = extract.lane_columns([task])
    y = torch.tensor([[c in labels[data.sample_ids[i]] for c in cols[0]] for i in rows], dtype=torch.float64)
    if not y.any(1).all() or y.sum(0).tolist() != hold['holdout_positives']:
        raise ValueError('Fold 0 supervision changed')
    heads = extract.fold_heads(model, cols)
    gate = corrected.gates.build(*heads, 1.)
    q, teacher_sha = train_teacher(task, data)
    cls, _ = extract.capture_pixels(model, data, cols, False, 64, 2)
    raw, fixed = prepare(data, cls, gate, q)
    gate.fit_pca(raw)
    # All people can contribute to image descriptors. Only official Task t
    # TRAIN people provide supervision, exactly once per annotated target.
    fit = replace(fixed, **{k: getattr(fixed, k)[rows] for k in
                            ('aligned', 'reference', 'score_inverse', 'score_reliable')})
    record = corrected.gates.train_prepared(fit, gate, y, 100)
    training.save_atomic(root/f'gate/task{task}.pt', dict(state=gate.state_dict(), history=record,
                                                        task=task, teacher_sha=teacher_sha))
    save_npz(root/f'gate/task{task}.npz', ids=np.array(data.sample_ids)[rows],
             roster_ids=np.asarray(data.sample_ids), labels=y.numpy(), cls=cls)
    print('train gate', task, len(data.names), len(rows), record['final_bce'], flush=True)
    return gate, dict(task=task, images=len(data.names), people=len(rows), teacher=teacher_sha,
                      steps=record['steps'], bce=record['final_bce'])


def evaluate(root, weights, source):
    set_seed(1, tf32=True)
    manifest = read(K7/'folds.json')
    root.mkdir(parents=True, exist_ok=True)
    gates, fits, checks = [], [], []
    for t in TASKS:
        model = training.load_evaluation_model(weights, t).requires_grad_(False).eval()
        if weights == BASE:
            checks.append(replay(model, t))
        gate, info = fit_gate(t, model, source, manifest, root)
        gates.append(gate)
        fits.append(info)
        del model
    if weights == BASE:
        write(root/'replay.json', checks)
    data, rows, teacher_sha = val_teacher()
    q = rows.pop('q_fixed_G')
    # Old lanes and heads are frozen. Evaluate each prefix at its own checkpoint.
    stages = []
    for t in TASKS:
        model = training.load_evaluation_model(weights, t).requires_grad_(False).eval()
        cols = extract.lane_columns(range(t+1))
        cls, native = extract.capture_pixels(model, data, cols, True, 64, 2)
        heads = []
        for u, col in enumerate(cols):
            w, b = extract.fold_heads(model, [col])
            g = gates[u]
            for x, y in [(w, g.head_weights), (b, g.head_biases)]:
                torch.testing.assert_close(x.double(), y, rtol=0, atol=0)
            with torch.no_grad():
                _, features = prepare(data, cls[:, u], g, q[:, list(col)])
                scores, _ = g.forward_prepared(features)
            heads.append(dict(rows, fusion=scores.numpy(), **{
                view: native[:, list(col), j] for j, view in enumerate(extract.VIEWS)}))
        report = metrics.summarize(heads, methods=METHODS, contrasts={}, draws=1, with_teacher=False)
        stage = report['stages'][-1]
        stages.append(stage)
        save_npz(root/f'val/task{t}.npz', **rows, **{
            k: np.concatenate([h[k] for h in heads], 1) for k in METHODS})
        print('val', t, {k: stage['metrics'][k]['mAP'] for k in METHODS}, flush=True)
        del model
    write(root/'validation.json', dict(split='val', arm=root.name, placements=SITES[root.name],
          seed=1, fold=0, teacher=teacher_sha, stages=stages, fits=fits, replay=checks,
          config_sha=sha256_file(weights/'config.json'), folds_sha=sha256_file(K7/'folds.json'),
          last=stages[-1]['metrics']['fusion']['mAP'],
          mean=float(np.mean([s['metrics']['fusion']['mAP'] for s in stages]))))


def compare():
    results, heads = {}, []
    for arm in SITES:
        record = read(ROOT/arm/'validation.json')
        results[arm] = dict(last=record['last'], mean=record['mean'],
                            stages=[s['metrics']['fusion']['mAP'] for s in record['stages']])
        with np.load(ROOT/arm/'val/task2.npz') as data:
            for t in TASKS:
                meta = {k:data[k] for k in ('image_ids','roster_ids','row_ids','targets26')}
                if arm == 'Base':
                    heads.append(meta)
                else:
                    for k, val in meta.items():
                        np.testing.assert_array_equal(val, heads[t][k])
                heads[t][arm] = data['fusion'][:, list(task_indices(t))]
    report = metrics.summarize(heads, draws=400, methods=tuple(SITES), with_teacher=False,
        contrasts={arm:{arm:1.,'Base':-1.} for arm in SITES if arm != 'Base'})
    for arm in SITES:
        np.testing.assert_allclose(results[arm]['last'], report['aggregate'][arm]['final_mAP'], atol=1e-9, rtol=0)
    write(ROOT/'summary.json', dict(validation=results, paired_task2=report['final_comparisons']))
    print(results, flush=True)


if __name__ == '__main__':
    compare()
