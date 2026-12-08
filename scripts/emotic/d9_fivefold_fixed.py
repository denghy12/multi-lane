"""Evaluate the constant Full=1 mixture separately on five archived EMOTIC fold models."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER
from scripts.emotic import d9_full_train_oof_eight_capture as capture
from scripts.emotic import d9_oof_shrink_eval as old
from scripts.emotic import d9_oof_shrink_fit as training
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_classwise_gate_audit import replay_metrics
from scripts.emotic.evaluate_d9_relation import write_json


B_ROOT = Path('../multi-lane-main-d9-oof-shrink-gate') / old.ROOT
OUT = Path('output/d9_fivefold_fixed/seed1')
TASKS = tuple(range(len(old.LIMITS) - 1))


def lock_identity(dest, phase):
    run = training.FOLD_REPO / training.FOLDS / phase
    return dict(code_sha256=sha256_file(Path(__file__)), validation_sha256=sha256_file(dest/'val.json'),
                original_validation_seal=sha256_file(run/'validation_seal.json'),
                partition_sha256=sha256_file(run/'folds.json'))


def official_stages(phase, split):
    archive = B_ROOT / phase / 'eight'
    report = read(archive / f'{split}_metrics.json')
    if split == 'val':
        require_digest(archive/'val_metrics.json', read(archive/'validation_seal.json')['inputs']['eight/val_metrics.json'])
    else:
        require_digest(archive/'validation_seal.json', report['validation_seal_sha256'])
    stages = []
    for t in TASKS:
        record = report['stages'][t]
        path = archive / f'{split}_predictions/task{t}.npz'
        require_digest(path, record['prediction_sha256'])
        with np.load(path, allow_pickle=False) as z:
            stage = {key:z[key] for key in ('sample_ids','image_ids','inverse','labels','reliable')}
        assert stage['labels'].shape == (len(stage['sample_ids']),old.LIMITS[t+1])
        assert record['classes'] == list(CLASS_ORDER[:old.LIMITS[t+1]])
        stages.append(stage)
    return stages


@torch.inference_mode()
def fold_results(phase, split, fold, official):
    folder = training.FOLDS / phase
    with training.archive_cwd(training.FOLD_REPO):
        _, terminal, heads = capture.load_capture(folder, fold, split)
        path, _ = capture.capture_paths(folder, fold, split)
        checksum = sha256_file(path)
    for attr,ref in [('sample_ids','sample_ids'),('image_ids','image_ids'),('targets','labels'),
                     ('inverse','inverse'),('reliable','reliable')]:
        np.testing.assert_array_equal(getattr(terminal,attr),official[-1][ref])

    fixed = torch.tensor([1.,0.,0.],dtype=torch.double).softmax(0)
    logits = []
    max_reference_error = 0.
    for t in TASKS:
        stage = old.lane(terminal,t)
        gate = old.model.build(*heads[t],alpha=1.).eval()
        prepared = gate.prepare(stage)
        raw = fixed[None,:,None].expand(len(stage.image_ids),3,512)
        values = gate._readout(prepared,raw)
        torch.testing.assert_close(values,prepared.reference,atol=1e-9,rtol=0)
        weights = gate.effective(raw[stage.inverse], stage.reliable)
        torch.testing.assert_close(weights.sum(1),torch.ones_like(weights[:,0]),rtol=0,atol=1e-12)
        assert not weights[~stage.reliable,2].count_nonzero()
        # Native per-view predictions have been archived in float32.
        branch = stage.branch_logits.double()
        closed_form = (branch*weights[:,:,0].unsqueeze(1)).sum(2)
        max_reference_error=max(max_reference_error,(values-closed_form).abs().max().item())
        torch.testing.assert_close(values,closed_form,atol=2e-5,rtol=1e-7)
        logits.append(values.numpy())
    all_logits=np.concatenate(logits,1)
    people={person:row for row,person in enumerate(terminal.sample_ids)}
    by_stage=[]
    for t,stage in enumerate(official):
        ids=np.asarray([people[person] for person in stage['sample_ids']])
        width=old.LIMITS[t+1]
        np.testing.assert_array_equal(terminal.targets[ids,:width],stage['labels'])
        np.testing.assert_array_equal(terminal.image_ids[terminal.inverse[ids]],stage['image_ids'][stage['inverse']])
        np.testing.assert_array_equal(terminal.reliable[ids],stage['reliable'])
        m=replay_metrics(all_logits[ids,:width],stage['labels'],stage['inverse'])
        by_stage.append(dict(task=t, images=len(stage['image_ids']), people=len(ids), **m))
    return dict(fold=fold,stages=by_stage,final_mAP=by_stage[-1]['mAP'],
                average_mAP=float(np.mean([stage['mAP'] for stage in by_stage])),
                capture_sha256=checksum,max_abs_native_float32_difference=max_reference_error)


def evaluate(phase,split):
    dest=OUT/phase
    dest.mkdir(parents=True,exist_ok=True)
    seal=dest/'validation_seal.json'
    if split=='test' or seal.exists():
        if read(seal)!=lock_identity(dest,phase):
            raise ValueError('Validation identity changed')
        if split=='val':
            return
    rosters=official_stages(phase,split)
    folds=[]
    for fold in range(5):
        result=fold_results(phase,split,fold,rosters)
        print(split,fold,result['final_mAP'],result['average_mAP'],flush=True)
        folds.append(result)
    average={k:float(np.mean([r[k] for r in folds])) for k in ('final_mAP','average_mAP')}
    average['by_stage']=[float(np.mean([r['stages'][t]['mAP'] for r in folds])) for t in TASKS]
    np.testing.assert_allclose(average['average_mAP'],np.mean(average['by_stage']),atol=1e-12,rtol=0)
    write_json(dest/f'{split}.json',dict(phase=phase,split=split,seed=1,head='own frozen Full head for each fold',
               score_policy='final-checkpoint frozen lanes, official stage people and cumulative labels',
               aggregation='arithmetic mean of five mAP scores; no prediction ensembling',
               folds=folds,aggregate=average))
    if split=='val':
        write_json(seal,lock_identity(dest,phase))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['smoke','formal'])
    parser.add_argument('split',choices=['val','test'])
    args=parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.phase,args.split)
