"""Fit class-specific prompt calibrators on the original held-out TRAIN people."""
import numpy as np
from scipy.special import expit

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, average_precision, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_eight import BRANCHES
from scripts.emotic.d9_cocoer_full_gate_predict import TEACHER
from scripts.emotic.d9_dual_prompt_scores import ROOT, original
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_prob_channel_capture import read_label_rows
from scripts.emotic.d9_prob_channel_policy import _calibrate, _label_logits
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


ARMS = ('A', 'B', 'C', 'D')


def read_scores(split):
    path = ROOT/f'{split}_scores.npz'
    require_digest(path, read(path.with_suffix('.json'))['sha256'])
    with np.load(path, allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def bank(table, rows, cols, arm):
    def take(name):
        return table[name][rows][:, :, cols].transpose(0, 2, 1).astype(np.float64)
    pos = take('positive')
    if arm == 'A':
        return pos
    if arm == 'B':
        return pos - take('negative')
    if arm in ('C', 'D'):
        return np.concatenate((pos, take('negative' if arm == 'C' else 'alternate')), axis=-1)
    raise ValueError(f'Unknown arm {arm}')


def features(values, face, fill):
    result = np.concatenate((values, np.broadcast_to(face[:, None, None], (*values.shape[:2], 1))), axis=-1)
    result[~face, :, 2:-1:3] = fill
    return result


def fit_model(values, face, labels, rows):
    usable = rows & face
    face_scores = values[:, :, 2::3]
    fill = face_scores[usable].mean(0) if usable.any() else np.zeros(face_scores.shape[1:])
    x = features(values, face, fill)
    return dict(fill=fill.tolist(), models=_calibrate(x[rows], labels[rows]))


def predict(model, values, face):
    return expit(_label_logits(model['models'], features(values, face, model['fill'])))


def quality(q, y):
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1-1e-12)
    count = int(y.sum())
    fp = recall = None
    if count:
        # All observations tied at the cutoff enter together.
        cutoff = np.sort(q[y == 1])[-int(np.ceil(.8*count))]
        chosen = q >= cutoff
        fp = int((chosen & (y == 0)).sum())
        recall = float(y[chosen].sum()/count)
    return dict(people=len(y), positives=count, ap=100*average_precision(q, y),
                bce=float(np.where(y, -np.log(q), -np.log1p(-q)).mean()),
                fp_at_recall80=fp, actual_recall=recall)


def negative_info(pos, neg, y):
    if not len(y):
        return dict(people=0, correlation=None, bins=[])
    edges = np.unique(np.quantile(pos, np.linspace(0, 1, 6)))
    bins = []
    for index in np.unique(np.searchsorted(edges[1:-1], pos, side='right')):
        take = np.searchsorted(edges[1:-1], pos, side='right') == index
        groups = [neg[take & (y == side)] for side in (0, 1)]
        bins.append(dict(positive_range=[float(pos[take].min()), float(pos[take].max())],
                         counts=[len(g) for g in groups],
                         negative_mean=[float(g.mean()) if len(g) else None for g in groups]))
    corr = float(np.corrcoef(pos, neg)[0, 1]) if pos.std() and neg.std() else None
    return dict(people=len(y), correlation=corr, bins=bins)


def fit(replay_only=False):
    historical, source = original('train')
    table = dict(historical, positive=historical['scores']) if replay_only else read_scores('train')
    ids = table['roster_ids']
    np.testing.assert_array_equal(ids, historical['roster_ids'])
    roles_path = BRANCHES/'train_image_roles.json'
    roles = read(roles_path)
    labels = read_label_rows('train', range(len(CLASS_ORDER)))
    owners = np.array([group_key(i, 'train') for i in ids])
    roles_mask = np.array([roles[i] == 'fusion' for i in owners])
    all_y = np.array([labels[i][1] if i in labels else np.zeros(len(CLASS_ORDER)) for i in ids])
    old_seal = read(TEACHER/'validation_seal.json')
    arms = ('A',) if replay_only else ARMS
    replay = []
    for task in range(len(TASK_SIZES)):
        cols = list(task_indices(task))
        name = f'fit/task{task}.json'
        require_digest(TEACHER/name, old_seal[name])
        archive = read(TEACHER/name)
        require_digest(roles_path, archive['identity']['roles_sha256'])
        if archive['train_clip_sha256'] != source['sha256']:
            raise ValueError('TRAIN positive cache differs from original teacher')
        ref = archive['teacher']
        rows = np.flatnonzero(roles_mask & all_y[:, cols].any(axis=1))
        y = all_y[rows][:, cols]
        face = table['roster_reliable'][rows]
        images, inv = np.unique(owners[rows], return_inverse=True)
        folds = np.empty(len(images), dtype=int)
        folds[np.random.default_rng(1).permutation(len(images))] = np.arange(len(images)) % 3
        splits = folds[inv]
        np.testing.assert_array_equal(y.sum(0), ref['actual_positive'])
        np.testing.assert_array_equal(np.bincount(folds), ref['oof_fold_images'])
        if len(rows) != ref['people'] or len(images) != archive['selector_images']:
            raise ValueError('TRAIN cohort does not reproduce original teacher')
        result = dict(task=task, labels=[CLASS_ORDER[c] for c in cols], people=len(y),
                      reliable_faces=int(face.sum()), archive_sha256=old_seal[name], arms={})
        outputs = dict(ids=ids[rows], images=images, image_folds=folds, person_fold=splits, labels=y, face=face)
        for arm in arms:
            values = bank(table, rows, cols, arm)
            oof = np.empty(y.shape)
            fold_models = []
            for fold in range(3):
                held = splits == fold
                model = fit_model(values, face, y, ~held)
                oof[held] = predict(model, values[held], face[held])
                fold_models.append(model)
            model = fit_model(values, face, y, np.ones(len(y), bool))
            if arm == 'A':
                expected = dict(fill=np.array(ref['face_fill'])[:,None], models=ref['models'])
                drift = float(np.abs(predict(model, values, face)-predict(expected, values, face)).max())
                np.testing.assert_allclose(drift, 0, atol=1e-9, rtol=0)
                np.testing.assert_array_equal((oof.astype(np.float32) > .3).sum(0), ref['oof_pseudo_positive'])
                replay.append(drift)
            outputs[arm] = oof
            result['arms'][arm] = dict(model=model, fold_models=fold_models,
                                       oof=[quality(q, truth) for q,truth in zip(oof.T, y.T)])
        if not replay_only:
            pos = bank(table, rows, cols, 'A')
            neg = bank(table, rows, cols, 'C')[:, :, 3:]
            result['negative_evidence'] = {}
            for j, label in enumerate(result['labels']):
                by_view = {}
                for v, view in enumerate(('Full','Person','Face')):
                    use = face if v == 2 else np.ones(len(face), bool)
                    by_view[view] = negative_info(pos[use,j,v], neg[use,j,v], y[use,j])
                result['negative_evidence'][label] = by_view
            out = ROOT/'fit'/f'task{task}.npz'
            save_npz(out, **outputs)
            result['oof_sha256'] = sha256_file(out)
            write_json(out.with_suffix('.json'), result)
    write_json(ROOT/('cpu_replay.json' if replay_only else 'fit_replay.json'), dict(max_q_error=replay))
    print('Positive TRAIN replay by task:', replay, flush=True)
