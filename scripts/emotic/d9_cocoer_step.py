"""Use only Task 0 TRAIN to choose the intensity of the unchanged affine workspace direction."""
import argparse

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_model import make_maps, predict_pair
from scripts.emotic.d9_cocoer_targets import fit_teacher
from scripts.emotic.d9_cocoer_workspace import OUT
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_prob_channel_policy import apply_policy
from scripts.emotic.d9_residual_eval import evaluate
from scripts.emotic.d9_residual_fit import Features, prepare_features
from scripts.emotic.d9_residual_run import CLIP, PRIOR, frozen_train
from scripts.emotic.evaluate_d9_relation import write_json


STEPS = (0., .0001, .001, .01, .1, 1.)


def inspect(off, on, y, owners):
    delta = on - off
    z = np.stack([off + step * delta for step in STEPS])
    losses = np.logaddexp(0., np.where(y, -z, z)).mean(2)
    counts = np.bincount(owners)
    return [dict(step=step, mAP=float(score), image_bce=float((np.bincount(owners, weights=b) / counts).mean()))
            for step, score, b in zip(STEPS, batch_map(z,y), losses)]


def run(prior, clip_root, out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    workspace_lock=read(out/'train_lock.json')
    model, fit, train, parent = frozen_train(prior, False)
    assert parent == workspace_lock['prior_train_lock_sha256']
    features = prepare_features(model, train, apply_policy(fit,train)['switched'])
    _, q, _ = fit_teacher(train, clip_root)
    head = make_maps(model, 'affine').eval().requires_grad_(False)
    face = train['reliable']
    off, on, _ = predict_pair(model, features, head, q, face)
    # Confirm varying the mapping's actual inner step matches logit interpolation.
    selected = np.arange(min(20, len(face)))
    part = Features(features.aligned[selected], features.weights[selected], features.baseline[selected],
                    features.owners[selected])
    _, actual, _ = predict_pair(model, part, head, q[selected], face[selected], inside_lr=.1)
    err = np.abs(actual - (off[selected] + .1 * (on[selected] - off[selected]))).max()
    np.testing.assert_allclose(err, 0., atol=1e-9, rtol=0)
    curve = inspect(off,on,train['labels'],train['inverse'])
    step = max(curve, key=lambda row:row['mAP'])['step']  # sorted grid: exact ties prefer smaller
    lock_path = out/'step_train_lock.json'
    write_json(lock_path, dict(train_grid=curve, selected=step, selection='highest TRAIN mAP',
                               numerical_interpolation_error=float(err),
                               workspace_train_lock=sha256_file(out/'train_lock.json')))
    lock_sha = sha256_file(lock_path)
    for split in ('val','test'):
        require_digest(lock_path, lock_sha)
        source_path = out/f'{split}_predictions.npz'
        require_digest(source_path, read(out/f'{split}_summary.json')['prediction_sha256'])
        with np.load(source_path, allow_pickle=False) as arrays:
            b = {k:arrays[k] for k in ('image_ids','sample_ids','labels','inverse')}
            off, on = arrays['affine_off_logits'], arrays['affine_on_logits']
        # Every score row is already in official scored-person order.
        b.update(score_rows=np.arange(len(off)),roster_ids=b['sample_ids'],roster_inverse=b['inverse'])
        pred = {'off':off, 'selected':off + step*(on-off), 'train_script_default':off+.1*(on-off)}
        metrics = evaluate(b, pred, draws=400, method_names=tuple(pred),
                           pairs=(('selected','off'),('train_script_default','off')))
        write_json(out/f'{split}_step_summary.json', dict(selected_step=step, results=metrics,
                   step_lock_sha256=lock_sha, input_sha256=sha256_file(source_path)))
        print(split,step,metrics['methods'],flush=True)


if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prior',type=Path,default=PRIOR)
    p.add_argument('--clip-root',type=Path,default=CLIP)
    p.add_argument('--out',type=Path,default=OUT/'formal')
    args=p.parse_args()
    run(args.prior,args.clip_root,args.out)
