"""Replace the image side of the seven-fold soft-BCE teacher with native Task CLS."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multi_lane.track_a import openai_clip_model
from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic import d9_dual_prompt_teacher as teacher
from scripts.emotic import d9_k7_consistent_fit as fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_eight_metrics import summarize
from scripts.emotic.d9_cocoer_full_gate import archive_predictions, verify_seal
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_k7_consistent import new_gate
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_capture import PROMPTS
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_r1_frozen_cross_view import input_paths

ROOT = Path('output/d9_taskcls_text/seed1')
BASE = Path('../multi-lane-main-d9-k7-consistent-two/output/d9_k7_consistent_two/seed1/soft/formal')
TEXT = ROOT/'texts.npz'


@torch.inference_mode()
def encode_text():
    from open_clip.tokenizer import tokenize
    path = input_paths().clip_checkpoint
    require_digest(path, OPENAI_VIT_B16_SHA256)
    model = openai_clip_model.build_model(torch.jit.load(str(path), map_location='cpu').state_dict())
    model = model.float().cuda().eval().requires_grad_(False)
    tokens = tokenize(list(PROMPTS))
    vectors = F.normalize(model.encode_text(tokens.cuda()).float(), dim=-1)
    save_npz(TEXT, vectors=vectors.cpu().numpy(), prompts=np.array(PROMPTS))


def scores(cls, face, texts):
    # The native head inputs already include the frozen CLIP visual projection.
    x = np.asarray(cls, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    valid = np.ones(norms.shape[:2], bool)
    valid[:, 2] = face
    if not (norms[valid] > 0).all() or not np.isfinite(norms).all():
        raise ValueError('Invalid native CLS norm on visible view')
    result = (x / np.maximum(norms, 1e-12)) @ texts.T
    result[~valid] = 0
    return result.transpose(0, 2, 1).astype(np.float64)


def text_rows(task):
    with np.load(TEXT) as data:
        np.testing.assert_array_equal(data['prompts'], PROMPTS)
        return data['vectors'][list(task_indices(task))]


def fit_teacher(task):
    texts = text_rows(task)
    folds = read(fit.K7/'folds.json')['folds']
    sources = read(fit.K7/f'fit/task{task}.json')['identity']['sources']
    ids, faces, values = [], [], []
    for fold, entry in enumerate(folds):
        held = entry['task_holdouts'][str(task)]['holdout_images']
        directory = fit.K7 if task else fit.FOLD_REPO/'output/d9_fold_count/seed1/k7/formal'
        path = directory/f'capture/fold{fold}'/(f'train/task{task}.npz' if task else 'train.npz')
        require_digest(path, sources[str(path.relative_to(fit.FOLD_REPO))])
        with np.load(path) as cap:
            take = np.isin(cap['image_ids'], held)
            np.testing.assert_array_equal(np.sort(cap['image_ids'][take]), np.sort(held))
            keep = np.repeat(take, cap['counts'])
            people = cap['roster_ids'][keep]
            face = cap['roster_reliable'][keep]
            ids.append(people)
            faces.append(face)
            values.append(scores(cap['cls'][keep], face, texts))
    ids, face, x = np.concatenate(ids), np.concatenate(faces), np.concatenate(values)
    index = {p:i for i,p in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError('Duplicated held-out person across visual folds')
    ref = fit.TEXT/f'fit/task{task}.npz'
    require_digest(ref, read(fit.TEXT/'validation_seal.json')['files'][f'fit/task{task}.npz'])
    with np.load(ref) as prior:
        rows = np.array([index[i] for i in prior['ids']])
        np.testing.assert_array_equal(face[rows], prior['face'])
        labels = prior['labels']
        group_fold = dict(zip(prior['images'], prior['image_folds']))
        slot = np.array([group_fold.get(group_key(p, 'train'), -1) for p in ids])
        np.testing.assert_array_equal(slot[rows], prior['person_fold'])
    q = np.full(x.shape[:2], np.nan)
    full = teacher.fit_model(x[rows], face[rows], labels, np.ones(len(rows), bool))
    for fold in (-1, 0, 1, 2):
        use = slot == fold
        model = full if fold == -1 else teacher.fit_model(x[rows], face[rows], labels, ~use[rows])
        if use.any():
            q[use] = teacher.predict(model, x[use], face[use])
    if not np.isfinite(q).all():
        raise ValueError('Missing cross-fitted teacher outputs')
    path = ROOT/'teacher'/f'task{task}.npz'
    save_npz(path, ids=ids, face=face, q=q, slot=slot)
    write_json(path.with_suffix('.json'), dict(model=full, sha256=sha256_file(path),
               text_sha256=sha256_file(TEXT), cohort_sha256=sha256_file(ref), people=len(rows)))


def teacher_path(task):
    return ROOT/'teacher'/f'task{task}.json'


def training_q(task):
    path = teacher_path(task).with_suffix('.npz')
    require_digest(path, read(teacher_path(task))['sha256'])
    with np.load(path) as data:
        return {p:i for i,p in enumerate(data['ids'])}, data['face'], data['q'], data['slot']


def deployment_q(task, cls, face):
    record = read(teacher_path(task))
    require_digest(TEXT, record['text_sha256'])
    face = np.asarray(face)
    return teacher.predict(record['model'], scores(cls, face, text_rows(task)), face)


def evaluate(split, smoke):
    root = ROOT/('smoke' if smoke else 'formal')
    config = dict(seed=1, teacher='native_task_cls_cosine', correction='soft', step=.001,
                  bootstrap=10 if smoke else 400, text_sha=sha256_file(TEXT),
                  gate_sha=[sha256_file(ROOT/f'formal/fit/task{i}.pt') for i in range(8)],
                  teacher_sha=[sha256_file(teacher_path(i)) for i in range(8)],
                  baseline=sha256_file(BASE/'validation_seal.json'))
    seal = verify_seal(root, config) if split == 'test' else None
    heads, provenance = visual.predict_split(split, {'taskcls':('soft', .001)}, 100 if smoke else None,
            gate_source=fit.K7, gate_reader=partial(new_gate, family='soft', root=ROOT), feature_teacher=deployment_q)
    path = BASE/f'{split}_predictions.npz'
    meta = BASE/f'{split}_summary.json'
    if split == 'val':
        require_digest(meta, read(BASE/'validation_seal.json')['files'][meta.name])
    else:
        require_digest(BASE/'validation_seal.json', read(meta)['validation_seal_sha256'])
    require_digest(path, read(meta)['prediction_sha256'])
    with np.load(path) as ref:
        index = {p:i for i,p in enumerate(ref['roster_ids'])}
        rows = [index[p] for p in heads[0]['roster_ids']]
        if not smoke and len(rows) != len(index):
            raise ValueError('Changed evaluation roster')
        for key in ('roster_ids','image_ids','targets26','row_ids'):
            np.testing.assert_array_equal(heads[0][key], ref[key][rows])
        for task, head in enumerate(heads):
            cols = list(task_indices(task))
            head['clip'] = ref['new'][rows][:,cols]
            head['clip_q'] = ref['teacher_prob'][rows][:,cols]
    methods = ('clip','taskcls')
    report = summarize(heads, draws=config['bootstrap'], methods=methods,
                       contrasts={'source':{'clip':-1.,'taskcls':1.}}, with_teacher=False)
    scored = np.argsort(heads[0]['row_ids'])
    scored = scored[heads[0]['row_ids'][scored] >= 0]
    labels = heads[0]['targets26'][scored]
    report['teacher_quality'] = {}
    for name, field in [('clip','clip_q'),('taskcls','teacher_prob')]:
        q = np.concatenate([h[field] for h in heads],axis=1)[scored]
        by_class = [teacher.quality(prob, y) for prob,y in zip(q.T,labels.T)]
        report['teacher_quality'][name] = dict(mean_ap=np.mean([v['ap'] for v in by_class]),
                                               mean_bce=np.mean([v['bce'] for v in by_class]))
    pred = root/f'{split}_predictions.npz'
    archive_predictions(pred, heads, methods)
    summary = root/f'{split}_summary.json'
    write_json(summary, dict(report, config=config, inputs=provenance, validation_seal_sha256=seal,
                             prediction_sha256=sha256_file(pred)))
    if split == 'val':
        write_json(root/'validation_seal.json', dict(config=config, files={p.name:sha256_file(p) for p in (pred,summary)}))
    print(report['aggregate'],report['final_comparisons'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['text','fit','val','test'])
    parser.add_argument('--task', type=int, choices=range(8), default=0)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.phase == 'text':
        encode_text()
    elif args.phase == 'fit':
        fit_teacher(args.task)
        fit.train(args.task,args.smoke,'soft',root=ROOT,teacher_loader=training_q,teacher_record=teacher_path(args.task))
    elif args.phase == 'test' and args.smoke:
        parser.error('Smoke uses Validation')
    else:
        evaluate(args.phase,args.smoke)
