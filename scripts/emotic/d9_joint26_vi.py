"""Train one 26-class teacher per visual holdout and one for deployment."""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts.emotic import d9_vi_schedules as vi
from scripts.emotic.d9_vi_schedules import teacher, read, save_npz, write_json, group_key
from scripts.emotic.d9_stack_protocol import SCHEDULES

BASE = Path('output/d9_joint26_vi/seed1')
NAME = 'joint26'


def cpu_device():
    return torch.device('cpu'), None


def configure(mode):
    vi.SIZES[NAME] = SCHEDULES[NAME]
    vi.SOURCE = BASE
    vi.ROOT = BASE/'correction'/mode
    vi.configure(NAME)
    teacher.claim_gpu = cpu_device
    if mode == 'smoke':
        teacher.TRAINING = dict(teacher.TRAINING, epochs=1)


def prepare_teacher(mode):
    # Start fitting on CPU while all eight visual models train. Run.prepare
    # will check this exact file against the later visual captures, row by row.
    manifest = read(BASE/NAME/mode/'folds.json')
    if (manifest['protocol'] != NAME or manifest['mode'] != mode
            or manifest['task_sizes'] != [26] or manifest['seed'] != 1):
        raise ValueError('Expected a single 26-class schedule')
    slots = vi.holdout_map(manifest)
    train = teacher.context('train')
    ids = train['ids']
    ix = {p:i for i,p in enumerate(ids)}
    fold = np.array([slots.get(group_key(p,'train'), -1) for p in ids])
    labels = teacher.read_label_rows('train', list(range(26)))
    spec = manifest['tasks']['0']
    scored = set(spec['all_score_ids'])
    if mode == 'formal' and (scored != set(labels) or (fold < 0).any()):
        raise ValueError('Joint training must cover the entire annotated TRAIN split')
    people = [p for p in labels if p in scored]
    rows = np.array([ix[p] for p in people])
    y = np.zeros((len(ids),26), dtype=np.float32)
    y[rows] = np.stack([labels[p][1] for p in people])
    vi.check_people(people, y[rows], spec)
    for i, f in enumerate(manifest['folds']):
        held = f['task_holdouts']['0']
        np.testing.assert_array_equal(sorted(ids[rows[fold[rows] == i]]), sorted(held['holdout_score_ids']))
    save_npz(teacher.FITS/'cohort0.npz', rows=rows, y=y, fold=fold)
    print('Joint teacher', mode, len(slots), 'images', len(rows), 'people', flush=True)
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context('spawn'),
                             initializer=configure, initargs=(mode,)) as pool:
        list(pool.map(teacher.fit_part, [('align',0,f,False) for f in range(-1,7)]))


def final_check(run):
    from scripts.emotic.d9_direction_permutation import batch_map
    report = {}
    for split in ('val','test'):
        summary = read(run.out/f'{split}_metrics.json')
        path = run.out/f'{split}_predictions/task0.npz'
        vi.require_digest(path, summary['stages'][0]['prediction_sha256'])
        with np.load(path) as data:
            y = data['targets']
            if y.shape != ((2397 if split == 'val' else 5368),26):
                raise ValueError('Wrong scoring population')
            metrics = {}
            for key in ('original','corrected'):
                raw = data[key]
                score = float(batch_map(raw[None],y)[0])
                np.testing.assert_allclose(score, summary['aggregate'][key]['final_mAP'], atol=1e-7, rtol=0)
                pred = torch.from_numpy(raw).float().sigmoid().gt(.5).numpy()
                hits = (pred & y.astype(bool)).sum(0)
                totals = pred.sum(0) + y.sum(0)
                metrics[key] = dict(mAP=score, cF1=float((200*hits/np.maximum(totals,1)).mean()),
                                    oF1=float(200*hits.sum()/totals.sum()))
            report[split] = metrics
    write_json(run.out/'joint_metrics.json', report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke','formal'))
    parser.add_argument('phase', choices=('teacher','val','test'))
    args = parser.parse_args()
    configure(args.mode)
    lock = teacher.ROOT/'validation_seal.json'
    if args.phase == 'teacher':
        if not lock.exists():
            prepare_teacher(args.mode)
        return
    run = vi.Run(NAME, args.mode)
    if args.phase == 'val':
        if lock.exists():
            if run.identity() != read(lock):
                raise ValueError('Sealed run changed')
            return
        run.prepare()
        run.fit_gate(0)
        run.evaluate('val')
    else:
        if args.mode != 'formal':
            raise ValueError('Smoke never reads Test')
        run.evaluate('test')
        final_check(run)


if __name__ == '__main__':
    main()
