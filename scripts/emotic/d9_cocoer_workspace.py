"""Isolate a temporary CocoER mapping update on frozen Task 0 original-image fusion."""
import argparse
from pathlib import Path

import numpy as np
import torch
import cvxopt

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cocoer_model as maps
from scripts.emotic.d9_cocoer_targets import apply_teacher, fit_teacher, pseudo_labels
from scripts.emotic.d9_prob_channel_live import get_live_split
from scripts.emotic.d9_prob_channel_policy import apply_policy
from scripts.emotic.d9_residual_eval import evaluate
from scripts.emotic.d9_residual_fit import prepare_features
from scripts.emotic.d9_residual_run import CLIP, PRIOR, frozen_train, verify_prior
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


UPSTREAM = 'dac8fc139e61b87f1bf0b27c581798df2a5a9d38'
OUT = Path('output/d9_cocoer_workspace/seed1')
NAMES = ('affine_off', 'affine_on', 'cocoer_off', 'cocoer_on')
PAIRS = (('affine_on', 'affine_off'), ('cocoer_on', 'cocoer_off'),
         ('cocoer_off', 'affine_off'), ('cocoer_on', 'affine_off'))


def predictions(model, prepared, heads, q, face):
    scores, checks = {}, {}
    for kind, head in heads.items():
        off, on, diagnostic = maps.predict_pair(model, prepared, head, q, face, inside_lr=1.)
        scores[kind+'_off'], scores[kind+'_on'] = off, on
        checks[kind] = diagnostic
    np.testing.assert_allclose(scores['affine_off'], prepared.baseline.numpy(), atol=1e-9, rtol=0)
    return scores, checks


def run(mode, prior, clip_root, out):
    smoke = mode == 'smoke'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model, policy, train, parent = frozen_train(prior, smoke)
    actions = apply_policy(policy, train)['switched']
    features = prepare_features(model, train, actions)
    teacher, oof, teacher_info = fit_teacher(train, clip_root)
    trained, history = maps.fit_maps(model, features, train['image_ids'], train['reliable'], smoke=smoke)
    param = out / 'hidden_mapping.pt'
    temp = param.with_suffix('.tmp')
    torch.save(trained.state_dict(), temp)
    temp.replace(param)
    teacher_path = out / 'clip_teacher.json'
    write_json(teacher_path, teacher)
    teacher = read(teacher_path)
    heads = {kind: maps.make_maps(model, kind) for kind in ('affine', 'cocoer')}
    heads['cocoer'].load_state_dict(torch.load(param, map_location='cpu', weights_only=True))
    for net in heads.values():
        net.requires_grad_(False).eval()
    train_pred, train_update = predictions(model, features, heads, oof, train['reliable'])
    train_scores = evaluate(train, train_pred, 10, method_names=NAMES, pairs=())
    lock = dict(seed=1, mode=mode, source_sha=UPSTREAM, qp_solver=cvxopt.__version__, inside_lr=1.,
                prior_train_lock_sha256=parent, mapping=history, teacher=teacher_info,
                train_scores=train_scores['methods'], train_update=train_update,
                maps_sha256=sha256_file(param), teacher_sha256=sha256_file(teacher_path))
    write_json(out/'train_lock.json', lock)
    sealed = {'train_lock.json': sha256_file(out/'train_lock.json'), param.name: lock['maps_sha256'],
              teacher_path.name: lock['teacher_sha256']}
    print('TRAIN locked', flush=True)
    del train, features, train_pred, trained
    seen_eval = set()
    for split in (('val',) if smoke else ('val','test')):
        for name, digest in sealed.items():
            require_digest(out / name, digest)
        block = get_live_split(model, split, smoke=smoke, fit=policy)
        ids = {key.partition(':')[2] for key in block['image_ids']}
        if seen_eval & ids:
            raise ValueError('Evaluation originals overlap between splits')
        seen_eval.update(ids)
        # Give the update every visible person. Official scoring membership enters only after inference.
        whole = dict(block, score_rows=np.arange(len(block['roster_ids'])), inverse=block['roster_inverse'])
        features = prepare_features(model, whole, block['live_policy']['switched'])
        face = block['roster_reliable']
        q = apply_teacher(teacher, clip_root, split, block['roster_ids'], face)
        raw, diag = predictions(model, features, heads, q, face)
        rows = block['score_rows']
        scores = {k: x[rows] for k,x in raw.items()}
        prior_error = None if smoke else verify_prior(prior, split, block, scores['affine_off'])
        stats = evaluate(block, scores, 10 if smoke else 400, method_names=NAMES, pairs=PAIRS)
        file = out / f'{split}_predictions.npz'
        save_npz(file, sample_ids=block['sample_ids'], image_ids=block['image_ids'], inverse=block['inverse'],
                 labels=block['labels'], teacher_prob=q[rows], **{k+'_logits': x for k,x in scores.items()})
        pseudo = pseudo_labels(q[rows])
        stats.update(update=diag, roster_people=len(face), known_faces=int(face.sum()),
                     teacher_positive=pseudo.sum(0).astype(int).tolist(),
                     teacher_positive_true=(pseudo * block['labels']).sum(0).astype(int).tolist(),
                     actual_positive=block['labels'].sum(0).astype(int).tolist(),
                     prior_max_abs=prior_error, prediction_sha256=sha256_file(file),
                     train_lock_sha256=sealed['train_lock.json'])
        summary = out / f'{split}_summary.json'
        write_json(summary, stats)
        for key, item in stats['methods'].items():
            print(split, key, item['mAP'], item['image_bce'], flush=True)
        if split == 'val':
            sealed.update({file.name: stats['prediction_sha256'], summary.name: sha256_file(summary)})
            write_json(out/'validation_seal.json', sealed)
            sealed['validation_seal.json'] = sha256_file(out/'validation_seal.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke','formal'))
    parser.add_argument('--prior', type=Path, default=PRIOR)
    parser.add_argument('--clip-root', type=Path, default=CLIP)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    run(args.mode, args.prior, args.clip_root, args.out/args.mode)
