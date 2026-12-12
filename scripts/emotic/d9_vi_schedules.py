"""Strict sevenfold text correction on archived or freshly trained EMOTIC schedules."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER
from scripts.emotic import d9_vi_repair_teacher as teacher
from scripts.emotic import d9_oof_shrink_model as gates
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import Stage
from scripts.emotic.d9_full_train_oof_fit import blank_capture, capture_rows
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_k7_consistent_fit import prepare_pair
from scripts.emotic.d9_oof_shrink_eval import summarize
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_d9_relation_training import save_atomic

SIZES = {'b10c4': (10,4,4,4,4), 'b6c5': (6,5,5,5,5), 'b8c6': (8,6,6,6)}
SOURCE = Path('../multi-lane-main-d9-seven-benchmark/output/d9_seven_benchmark/seed1')
CLIP = Path('../multi-lane-main-d9-vi-repair/output/d9_vi_repair/seed1/features')
ROOT = Path('output/d9_vi_schedules/seed1')
STEP = .003


def columns(protocol, task):
    sizes = SIZES[protocol]
    start = sum(sizes[:task])
    return list(range(start, start + sizes[task]))


def check_people(ids, targets, spec):
    if (len(ids) != len(set(ids)) or set(ids) != set(spec['all_score_ids'])
            or not np.isin(targets, (0,1)).all() or not targets.any(1).all()):
        raise ValueError('Expected only original current-positive training people')


def holdout_map(manifest):
    result = {}
    for i, fold in enumerate(manifest['folds']):
        if fold['fold'] != i:
            raise ValueError('Unexpected fold order')
        for key in fold['holdout_images']:
            if key in result:
                raise ValueError('Duplicate original image across folds')
            result[key] = i
    if set(result) != set(manifest['all_image_ids']) or len(manifest['folds']) != 7:
        raise ValueError('Incomplete visual fold map')
    return result


class Run:
    def __init__(self, protocol, mode='formal'):
        self.mode = mode
        self.protocol = protocol
        self.src = SOURCE/protocol/mode
        self.out = ROOT/protocol
        self.seal = read(self.src/'validation_seal.json')
        self.folds = self.signed('folds.json')
        self.manifest = read(self.folds)
        m = self.manifest
        if (m['protocol'] != protocol or tuple(m['task_sizes']) != SIZES[protocol]
                or m['mode'] != mode or m['seed'] != 1 or m['n_folds'] != 7):
            raise ValueError('Wrong source schedule')
        self.slots = holdout_map(m)
        self.tasks = range(len(SIZES[protocol]))
        self.lock = self.out/'validation_seal.json'

    def signed(self, name):
        p = self.src/name
        require_digest(p, self.seal[str(p.relative_to(SOURCE.parents[2]))])
        return p

    def capture(self, split, task, fold=None):
        arm = 'full' if fold is None else f'fold{fold}'
        path = self.src/'capture'/arm/split/f'task{task}.npz'
        meta = read(path.with_suffix('.json'))
        info = meta['identity']
        if (info['protocol'] != self.protocol or info['split'] != split or info['fold'] != fold
                or info['folds_sha256'] != sha256_file(self.folds) or meta['task'] != task
                or meta['class_indices'] != columns(self.protocol, task)
                or meta['view_order'] != ['full','person','face'] or info['smoke'] != (self.mode == 'smoke')):
            raise ValueError(f'Capture mismatch {path}')
        digest = meta['sha256']
        if split == 'train':
            sources = read(self.signed(f'fit/task{task}.json'))['sources']
            if digest != sources[0 if fold is None else fold+1]:
                raise ValueError('Visual training sources changed')
        require_digest(path, digest)
        with np.load(path) as archive:
            a = dict(archive)
        ids, roster = a['sample_ids'], a['roster_ids']
        index = {p:i for i,p in enumerate(roster)}
        owners = torch.from_numpy(np.repeat(np.arange(len(a['image_ids'])), a['counts']))
        rows = torch.tensor([index[p] for p in ids])
        face = torch.from_numpy(a['roster_reliable'])
        np.testing.assert_array_equal([group_key(p, split) for p in roster], a['image_ids'][owners.numpy()])
        if len(index) != len(roster) or len(set(ids)) != len(ids):
            raise ValueError('Duplicate person')
        if split == 'train':
            spec = self.manifest['tasks'][str(task)]
            if fold is not None:
                spec = self.manifest['folds'][fold]['task_holdouts'][str(task)]
                spec = dict(all_score_ids=spec['holdout_score_ids'], all_image_ids=spec['holdout_images'])
            check_people(ids, a['targets'], spec)
            np.testing.assert_array_equal(sorted(a['image_ids']), sorted(spec['all_image_ids']))
        stage = Stage(torch.from_numpy(a['cls']), face, owners, rows, torch.from_numpy(a['targets']),
                      face[rows], owners[rows], torch.from_numpy(a['branch_logits']), a['image_ids'],
                      ids, roster, a['counts'], info)
        return stage, (a['head_weight'], a['head_bias'])

    def original(self, task):
        return torch.load(self.signed(f'fit/task{task}.pt'), map_location='cpu', weights_only=True)['models']['B']

    def prepare(self):
        data = teacher.context('train')
        teacher.inputs(data, 'align', 'train')
        ids = data['ids']
        order = {p:i for i,p in enumerate(ids)}
        slots = np.array([self.slots.get(group_key(p,'train'), -1) for p in ids])
        if self.mode == 'formal' and (slots < 0).any():
            raise ValueError('Missing formal fold assignment')
        np.testing.assert_array_equal(np.repeat(data['image_ids'],data['counts']),
                                      [group_key(p,'train') for p in ids])
        if len(order) != len(ids):
            raise ValueError('Duplicate CLIP person')
        audit = []
        for t in self.tasks:
            full, _ = self.capture('train', t)
            # Only the official supervised rows get targets. Other people are inputs only.
            rows = np.array([order[p] for p in full.sample_ids])
            y = np.zeros((len(ids), len(columns(self.protocol,t))), np.float32)
            y[rows] = full.targets.numpy()
            np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(y.any(1)))
            counts = []
            for f in range(7):
                fold, _ = self.capture('train',t,f)
                held = rows[slots[rows] == f]
                np.testing.assert_array_equal(sorted(ids[held]), sorted(fold.sample_ids))
                np.testing.assert_array_equal(y[[order[p] for p in fold.sample_ids]], fold.targets.numpy())
                np.testing.assert_array_equal(data['face'][[order[p] for p in fold.roster_ids]],
                                              fold.roster_reliable.numpy())
                counts.append(len(held))
            save_npz(teacher.FITS/f'cohort{t}.npz', rows=rows, y=y, fold=slots)
            audit.append(dict(task=t, scored=len(rows), held=counts, extra=0,
                              classes=[CLASS_ORDER[i] for i in columns(self.protocol,t)]))
            print('Verified seven folds', self.protocol, audit[-1], flush=True)
        write_json(self.out/'audit.json', dict(tasks=audit, folds_sha256=sha256_file(self.folds),
                   seed=1, step=STEP, teacher=teacher.TRAINING, gate_steps=5 if self.mode == 'smoke' else 100))

    def corrected(self, stage, model, heads, q):
        # Correct all visible people before pooling, restrict loss/readout to original rows.
        roster = replace(stage, inverse=stage.roster_inverse, score_rows=torch.arange(len(stage.roster_ids)))
        _, updated = prepare_pair(roster, model, heads, q, 'direct_soft', STEP)
        rows = stage.score_rows
        return replace(updated, aligned=updated.aligned[rows], reference=updated.reference[rows],
                       score_reliable=stage.reliable, score_inverse=stage.inverse)

    def fit_gate(self, task):
        teacher.assemble('align', task)
        order, face, q, slot = teacher.train_q('strict', task)
        full, heads = self.capture('train', task)
        saved = self.original(task)
        model = gates.build(*(torch.from_numpy(h) for h in heads), 1.)
        for key in ('pca_center','pca_basis'):
            getattr(model,key).copy_(saved[key])
        ready = blank_capture(model.prepare(full))
        seen = np.zeros(len(full.image_ids), int)
        for f in range(7):
            stage, native = self.capture('train',task,f)
            ix = [order[p] for p in stage.roster_ids]
            np.testing.assert_array_equal(slot[ix], np.full(len(ix), f))
            np.testing.assert_array_equal(face[ix], stage.roster_reliable.numpy())
            p = self.corrected(stage, model, native, q[ix])
            images = np.flatnonzero(np.isin(full.image_ids, stage.image_ids))
            own, people, rows = capture_rows(full, stage, images)
            ready.image_means[images] = p.image_means[own]
            ready.aligned[people] = p.aligned[rows]
            ready.reference[people] = p.reference[rows]
            seen[images] += 1
        np.testing.assert_array_equal(seen, np.ones_like(seen))
        hist = gates.train_prepared(ready, model, full.targets, 5 if self.mode == 'smoke' else 100)
        dest = self.out/'fit'/f'task{task}.pt'
        save_atomic(dest, model.state_dict())
        write_json(dest.with_suffix('.json'), dict(task=task, history=hist, sha256=sha256_file(dest)))
        print('Fitted gate', self.protocol, task, hist['final_bce'], flush=True)

    def identity(self):
        files = [self.out/'audit.json', self.out/'val_metrics.json', Path(__file__),
                 Path(teacher.__file__), self.src/'validation_seal.json']
        for t in self.tasks:
            files += [self.out/'fit'/f'task{t}.pt', self.out/'strict/teacher'/f'task{t}.json',
                      self.out/'val_predictions'/f'task{t}.npz']
        return {str(p):sha256_file(p) for p in files}

    @torch.no_grad()
    def evaluate(self, split, replay=False):
        if split == 'test' and read(self.lock) != self.identity():
            raise ValueError('Validation seal changed')
        data = teacher.context(split)
        x = teacher.inputs(data,'align',split)
        lookup = {p:i for i,p in enumerate(data['ids'])}
        results = read(self.src/f'{split}_metrics.json')
        if split == 'test':
            require_digest(self.src/'validation_seal.json', results['validation_seal_sha256'])
        else:
            self.signed('val_metrics.json')
        scores = {'original': [], 'corrected': []}
        report = []
        for t in self.tasks:
            stage, heads = self.capture(split,t)
            if t == 0:
                first = stage
            else:
                for key in ('image_ids','roster_ids','sample_ids','targets','roster_reliable'):
                    np.testing.assert_array_equal(getattr(first,key), getattr(stage,key))
            ix = [lookup[p] for p in stage.roster_ids]
            np.testing.assert_array_equal(data['face'][ix], stage.roster_reliable.numpy())
            gate = gates.build(*(torch.from_numpy(h) for h in heads),1.)
            gate.load_state_dict(self.original(t))
            scores['original'].append(gate.forward_prepared(gate.prepare(stage))[0].numpy())
            if not replay:
                path = self.out/'fit'/f'task{t}.pt'
                require_digest(path,read(path.with_suffix('.json'))['sha256'])
                gate.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                q = teacher.deploy('strict', t, x[ix])
                updated = self.corrected(stage, gate, heads, q)
                scores['corrected'].append(gate.forward_prepared(updated)[0].numpy())
            stop = columns(self.protocol,t)[-1]+1
            rows = np.flatnonzero(stage.targets[:,:stop].numpy().any(1))
            z = {name:np.concatenate(seq,axis=1)[rows] for name,seq in scores.items() if seq}
            old = self.src/f'{split}_predictions'/f'task{t}.npz'
            require_digest(old,results['stages'][t]['prediction_sha256'])
            with np.load(old) as ref:
                np.testing.assert_array_equal(ref['sample_ids'],stage.sample_ids[rows])
                np.testing.assert_array_equal(ref['targets'],stage.targets[rows,:stop].numpy())
                np.testing.assert_allclose(z['original'],ref['B'],atol=1e-9,rtol=0)
            images, inv = np.unique(stage.inverse[rows].numpy(), return_inverse=True)
            current = replace(stage,targets=stage.targets[rows,:stop],inverse=torch.from_numpy(inv),
                              sample_ids=stage.sample_ids[rows],image_ids=stage.image_ids[images],
                              reliable=stage.reliable[rows],score_rows=stage.score_rows[rows])
            metrics,_ = summarize(current,z,list(CLASS_ORDER[:stop]),slice(columns(self.protocol,t)[0],stop))
            np.testing.assert_allclose(metrics['original']['mAP'], results['stages'][t]['metrics']['B']['mAP'], atol=1e-8,rtol=0)
            print(split, self.protocol, t, {k:v['mAP'] for k,v in metrics.items()},flush=True)
            if replay:
                continue
            path = self.out/f'{split}_predictions'/f'task{t}.npz'
            save_npz(path,sample_ids=current.sample_ids,image_ids=current.image_ids,targets=current.targets.numpy(),
                     inverse=inv,reliable=current.reliable.numpy(),**z)
            report.append(dict(task=t,classes=CLASS_ORDER[:stop],images=len(images),people=len(rows),
                               metrics=metrics,prediction_sha256=sha256_file(path)))
        if replay:
            return
        avg = {k:dict(final_mAP=m['mAP'], average_mAP=float(np.mean([s['metrics'][k]['mAP'] for s in report])),
                      final_image_bce=m['image_bce']) for k,m in metrics.items()}
        write_json(self.out/f'{split}_metrics.json',dict(protocol=self.protocol,split=split,stages=report,
                   aggregate=avg,validation_seal_sha256=sha256_file(self.lock) if split=='test' else None))
        if split=='val':
            write_json(self.lock,self.identity())
        print('Complete', self.protocol,split,avg,flush=True)


def configure(protocol):
    # One schedule per interpreter. Reuse the original teacher, nested calibration and deployment code.
    from functools import partial
    from scripts.emotic import d9_vi_repair_capture as capture
    teacher.ROOT = ROOT/protocol
    teacher.FITS = teacher.ROOT/'teachers'
    teacher.FEATURES = CLIP
    teacher.VARIANTS = {'strict':'align'}
    teacher.task_indices = partial(columns,protocol)
    capture.FEATURES = ROOT/'locks'
    capture.FEATURES.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('protocol',choices=SIZES)
    ap.add_argument('phase',choices=['check','fit','val','test'])
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    configure(args.protocol)
    run=Run(args.protocol)
    if args.phase != 'test' and run.lock.exists():
        if read(run.lock) != run.identity():
            raise ValueError('Locked run changed')
        return
    if args.phase=='check':
        run.prepare()
        run.evaluate('val',replay=True)
        teacher.fit_part(('align',0,0,True))
    elif args.phase=='fit':
        import multiprocessing as mp
        jobs=[('align',t,f,False) for t in run.tasks for f in range(-1,7)]
        with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn'),
                                 initializer=configure,initargs=(args.protocol,)) as pool:
            list(pool.map(teacher.fit_part,jobs))
            list(pool.map(run.fit_gate,run.tasks))
    else:
        run.evaluate(args.phase)


if __name__=='__main__':
    main()
