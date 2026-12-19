"""Rebuild cross-fitted probabilities and nested temperatures on the CPU."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

from scripts.emotic import d9_vi_repair_teacher as teacher
from scripts.emotic.d9_fair_partition import (
    MODES, ROOT, read, sha, stage, advance, columns, build_joint_source, input_paths, image_key,
    require_digest, write_identity, digest)
from scripts.emotic.d9_summary_readout import save_npz

ORIGINAL = Path('../multi-lane-main-d9-vi-repair/output/d9_vi_repair/seed1')


def setup(mode):
    root = ROOT/mode
    teacher.ROOT = root
    teacher.FITS = root/'teachers'
    teacher.FEATURES = ORIGINAL/'features'
    teacher.VARIANTS = {'G':'align'}
    teacher.claim_gpu = lambda: ('cpu',None)
    teacher.inputs.__kwdefaults__ = dict(features=teacher.FEATURES)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def prepare():
    data = teacher.context('train')
    index = {p:i for i,p in enumerate(data['ids'])}
    assert len(index)==len(data['ids'])
    owner = np.repeat(data['image_ids'],data['counts'])
    np.testing.assert_array_equal(owner,[image_key(p) for p in data['ids']])
    source=build_joint_source(input_paths(),'train')
    names=np.array([image_key(p) for p in source.sample_ids])
    plans={mode:{} for mode in MODES}
    for t in range(8):
        current=columns(source.targets,t)
        s=stage(names,current)
        original=ORIGINAL/f'teachers/cohort{t}.npz'
        sealed=read(ORIGINAL/f'teachers/align/task{t}/fold-1.json')['params']
        require_digest(original,sealed['cohort'])
        with np.load(original) as old:
            rows=old['rows']
            y=np.zeros_like(old['y'])
            y[rows]=old['y'][rows]
        raw=[index[str(source.sample_ids[i])] for i in s.active]
        np.testing.assert_array_equal(sorted(rows),sorted(raw))
        np.testing.assert_array_equal(y[raw],current[s.active])
        for mode in MODES:
            here=advance(mode,plans[mode],s)
            # Only current images and their context people are assigned here.
            slot=np.array([here.get(n,-1) for n in owner])
            assert np.all(slot[rows]>=0)
            save_npz(ROOT/mode/f'teachers/cohort{t}.npz',rows=rows,y=y,fold=slot)
    for m in MODES:
        assert digest(plans[m])==read(ROOT/'audit/pass.json')['plans'][m]['sha256']
    print('Matched original TRAIN label and person order at all eight stages',flush=True)


def fit(job):
    mode,t,fold=job
    setup(mode)
    teacher.fit_part(('align',t,fold,False))
    p=teacher.FITS/f'align/task{t}/fold{fold}.pt'
    if fold==-1 or (mode=='online' and t==0):
        # Deployment is independent of folds, and Online Task 0 must replicate Offline.
        old=ORIGINAL/f'teachers/align/task{t}/fold{fold}.pt'
        require_digest(old,read(old.with_suffix('.json'))['sha256'])
        def params(path):
            return torch.load(path,map_location='cpu',weights_only=True)['state']
        a,b=params(p),params(old)
        for name in a:
            torch.testing.assert_close(a[name],b[name],rtol=1e-6,atol=1e-6)
    return job


def main():
    prepare()
    # Teachers are task-local with no parameters carried between tasks.
    jobs=[(mode,t,f) for t in (0,3,1,4,5,7,2,6) for mode in MODES for f in range(-1,7)]
    with ProcessPoolExecutor(12) as pool:
        for mode,t,f in pool.map(fit,jobs):
            if f==6:
                setup(mode)
                teacher.assemble('align',t)
                dest=ROOT/mode/f'G/teacher/task{t}.json'
                if mode=='online' and t==0:
                    old=ORIGINAL/'G/teacher/task0'
                    with np.load(dest.with_suffix('.npz')) as a,np.load(old.with_suffix('.npz')) as b:
                        mask=a['slot']>=0
                        np.testing.assert_array_equal(a['slot'][mask],b['slot'][mask])
                        np.testing.assert_allclose(a['q'][mask],b['q'][mask],atol=1e-6,rtol=1e-6)
                    np.testing.assert_allclose(read(dest)['temperature'],read(old.with_suffix('.json'))['temperature'],
                                               atol=1e-6,rtol=1e-6)
                write_identity(dest.with_suffix('.ok'),dict(sha256=sha(dest)))
    print('All 16 calibrated teachers ready',flush=True)


if __name__=='__main__':
    main()
