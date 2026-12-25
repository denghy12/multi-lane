"""Replay the audited EMOTIC category-only EmoGrowth recipe on BoLD."""
import csv
import fcntl
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .all.baseline import source
from .all.common import (CLIP, COUNTS, DATA, INCREMENTAL, SIZES, read, records,
                         sha, spec, write)
from .all.metrics import stage, summary

ARCHIVE = Path('../emotic_benchmark_runs/emogrowth_seed1_20261218')
CODE = ARCHIVE / 'code'
UPSTREAM = Path('../EmoGrowth-old')
ROOT = Path('output/bold_emogrowth/seed1')
REV = '5e1b27388520239dce4196575ad6a853f367d625'
FIELDS = ['mAP', 'cF1', 'oF1', 'average_mAP']


def audit():
    assert subprocess.check_output(['git', '-C', CODE, 'rev-parse', 'HEAD'], text=True).strip() == REV
    subprocess.run(['git', '-C', CODE, 'diff', '--quiet', 'HEAD', '--', 'benchmarks', 'clip',
                    'src', 'evaluation_metrics.py'], check=True)
    with (ARCHIVE/'results/verified.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['method'] == 'EmoGrowth-noVAD']
    assert len(rows) == 4
    for p in INCREMENTAL:
        r, = [r for r in rows if r['protocol'] == f'emotic_{p}_v0.1']
        assert r['git_commit'] == REV and r['seed'] == '1' and r['memory'] == '0'
        assert int(r['tasks']) == len(SIZES[p])
    train, val = records('train'), records('val')
    assert len(train) == 9222 and len(val) == 1153
    assert {r['movie_id'] for r in train}.isdisjoint(r['movie_id'] for r in val)
    for samples in (train, val):
        assert len({r['sample_id'] for r in samples}) == len(samples)
        assert all((DATA/r['image_path']).is_file() for r in samples)
    print('Archive and BoLD data checks passed', flush=True)


def check_history(hist, n, t):
    epochs = hist[:-1]
    assert len(epochs) == (40 if t == 0 else 30)
    assert all(r['train_n'] == n and np.isfinite([r['val_mAP'], r['loss']]).all() for r in epochs)
    assert hist[-1]['selected_epoch'] == max(epochs, key=lambda r: r['val_mAP'])['epoch']


def run(p, mode):
    assert p in INCREMENTAL and mode in ('formal', 'smoke')
    smoke = mode == 'smoke'
    out = ROOT/mode/p
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out/'metrics.json').exists():
        return
    sys.path.insert(0, str(CODE.resolve()))
    from benchmarks.emotic_mlcil import runner as R, data_module as dm
    from benchmarks.emotic_mlcil.methods.emogrowth.method import EmoGrowth

    proto = R.BenchmarkProtocol.from_dict(spec(p, 'A')).with_seed(1)
    archived = ARCHIVE/f'results/benchmarks/emotic_{p}_v0.1/A/EmoGrowth-noVAD/seed1/config_resolved.json'
    ref = read(archived)
    assert proto.threshold == 0.5 and ref['protocol']['tasks'] == spec(p, 'A')['tasks']
    model = EmoGrowth(proto, UPSTREAM, CLIP, use_vad=False)
    assert model.resolved_method_config() == ref['method']['options']
    assert model.method_name == ref['method']['name'] == 'EmoGrowth-noVAD'
    batch = ref['runner']['train_batch_size']
    workers = ref['runner']['num_workers']
    assert batch == ref['runner']['eval_batch_size'] == 128 and workers == 2
    runner = R.BenchmarkRunner(proto, None, model, None, batch, batch, workers)
    sources = {s: source(dm.EMOTIC, s, proto.class_order, 'full', transform)
               for s, transform in zip(('train', 'val'), R._legacy_emotic_transforms())}
    config = dict(protocol=proto.protocol_id, tasks=SIZES[p], seed=1, mode=mode, memory=0,
                  threshold=proto.threshold, method=ref['method'], batch=batch, workers=workers,
                  archive=REV, upstream=model.upstream_commit, reference=sha(archived),
                  train_sha=sha(DATA/'annotations/train.jsonl'), val_sha=sha(DATA/'annotations/val.jsonl'),
                  reporting_split='val', selection_split='val', clip=str(CLIP))
    if (out/'config.json').exists():
        assert read(out/'config.json') == config
    write(out/'config.json', config)

    def loader(t, split, report=False):
        ds = sources[split]
        train = split == 'train'
        active = proto.seen_class_indices(t) if report else proto.current_class_indices(t)
        indices = [i for i, y in enumerate(ds.targets) if report or set(active).intersection(y)]
        if train:
            assert len(indices) == COUNTS[p][t]
        if smoke:
            indices = indices[:256 if train else 128]
        view = dm._ProtocolDatasetView(ds, indices, ds.sample_ids, active, 26,
                                       proto.class_order_hash, split, report)
        raw = torch.utils.data.DataLoader(view, batch_size=batch, shuffle=train,
                pin_memory=train, num_workers=workers, drop_last=False,
                collate_fn=dm._collate_evaluation if report else dm._collate_train)
        return raw if report else dm.MethodDataLoader(raw)

    stages = []
    resume = True
    for t in range(2 if smoke else len(SIZES[p])):
        prefix = out/f'task{t}'
        if prefix.with_suffix('.json').exists():
            stages.append(read(prefix.with_suffix('.json')))
            continue
        if t and resume:
            prev = out/f'task{t-1}'
            model.load_checkpoint(prev.with_suffix('.pth'))
            a, b, c, d = torch.load(prev.with_suffix('.rng'))
            random.setstate(a)
            np.random.set_state(b)
            torch.set_rng_state(c)
            torch.cuda.set_rng_state(d)
        resume = False
        start = time.monotonic()
        model.begin_task(runner.task_context(t))
        model.train_task(loader(t, 'train'), loader(t, 'val'))
        hist = model.training_log_records()
        check_history(hist, 256 if smoke else COUNTS[p][t], t)
        pred = model.predict_scores(loader(t, 'val', True))
        arrays = dict(scores=pred.scores.numpy(), ids=np.asarray(pred.sample_ids), targets=pred.targets.numpy())
        row = stage(p, t, **arrays, smoke=smoke)
        np.savez_compressed(prefix.with_suffix('.npz'), **arrays)
        write(prefix.with_suffix('.history.json'), hist)
        model.save_checkpoint(prefix.with_suffix('.pth'))
        model.end_task()
        torch.save((random.getstate(), np.random.get_state(), torch.get_rng_state(),
                    torch.cuda.get_rng_state()), prefix.with_suffix('.rng'))
        row.update(seconds=time.monotonic()-start, peak_MiB=torch.cuda.max_memory_allocated()//2**20)
        write(prefix.with_suffix('.json'), row)
        stages.append(row)
        print(time.ctime(), p, mode, t, row, flush=True)
    write(out/'metrics.json', summary(stages))


def verify():
    table = []
    for p in INCREMENTAL:
        out = ROOT/'formal'/p
        stages = []
        for t, n in enumerate(COUNTS[p]):
            path = out/f'task{t}'
            hist = read(path.with_suffix('.history.json'))
            check_history(hist, n, t)
            ckpt = torch.load(path.with_suffix('.pth'), map_location='cpu')
            assert ckpt['task'] == t and ckpt['selected_epoch'] == hist[-1]['selected_epoch']
            assert ckpt['method'] == 'EmoGrowth-noVAD' and ckpt['options']['affect_kd'] == 0
            with np.load(path.with_suffix('.npz')) as z:
                stages.append(stage(p, t, z['scores'], z['ids'], z['targets']))
        data = summary(stages)
        assert data == read(out/'metrics.json')
        for pop, obj in data.items():
            last = obj['summary']
            table.append([p, 'EmoGrowth', 0, pop, len(stages), last['samples'], *[last[k] for k in FIELDS]])
    with (ROOT/'results.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['protocol', 'method', 'memory', 'population', 'stages', 'persons',
                         'Last_mAP', 'cF1', 'oF1', 'Avg_mAP'])
        writer.writerows(table)
    print((ROOT/'results.csv').read_text())


if __name__ == '__main__':
    if sys.argv[1] == 'audit':
        audit()
    elif sys.argv[1] == 'verify':
        verify()
    else:
        run(*sys.argv[1:])
