"""Original image splits, canonical pixels and frozen checkpoint provenance."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from multi_lane.track_a.pcps_guard import ARMS, SCALES
from multi_lane.track_a.runner import TASK_SIZES, task_indices, set_seed
from scripts.emotic.pcps_capture import (K0,K7,OriginalImages,input_paths,original_path,read,write_json,
                                       sha256_file,require_digest,train,store,checked)
from scripts.emotic.pcps_train import conditions
from scripts.emotic.d9_full_train_oof_stage1 import write_identity

BASE = Path('output/pcps_guard/seed1')
ROOT = BASE/'formal'
PREV = Path('../multi-lane-main-pcps-b5c3/output/pcps_b5c3/seed1')
SPLITS = PREV/'formal/folds.json'
CONFIG = dict(seed=1, schedule=list(TASK_SIZES),arms=list(ARMS),scales=list(SCALES),
              epochs=30,batch=64,rank=32,block=10,loss='BCE',condition_seed=1701,
              optimizer='Adam',lr=.0004,wd=0.,scheduler='cosine_epoch',
              preprocessing='canonical CLIP, no stochastic augmentation',
              frozen='full including classifier, body, face, teacher',
              activation='FP16 autocast prefix, float32 readout difference relative to native output',
              gate='7-fold AdamW lr .003 wd .01 100 steps, direct_soft .003')


def init():
    torch.set_num_threads(1)
    set_seed(1,False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False


def name(f):
    return 'full' if f<0 else f'fold{f}'


def feature(split,t,f):
    return ROOT/f'features/{name(f)}/{split}/task{t}.npz'


def weights(t,f):
    return ROOT/f'branches/{name(f)}/task{t}.pt'


def checkpoint(t,f):
    ident=read(original_path('train',t,f).with_suffix('.json'))['identity']
    if f<0:
        d=Path(ident['source_path'])
    else:
        assert ident['fold']==f
        d=(K7 if t else K0)/'branches'/name(f)
    cp=d/f'compact_checkpoints/task{t}.pth'
    cfg=d/'config.json'
    if f<0 or not t:
        csha,wsha=ident['config_sha256'],ident['checkpoint_sha256']
    else:
        files=ident['branch_files']
        csha,wsha=files['config.json'],files[f'compact_checkpoints/task{t}.pth']
    require_digest(cfg,csha)
    require_digest(cp,wsha)
    config=read(cfg)
    assert config['seed']==1 and config['precision']=='bf16' and not config['smoke']
    if f>=0:
        assert config['fold']==f
    return config,cp,wsha


def load_branch(t,f,net=None):
    config,cp,digest=checkpoint(t,f)
    branch=config['branches']['full']
    assert branch['r1_kind']=='native' and branch['num_prompt_layers']==5
    if net is None:
        net=train.model_from_config(branch,input_paths().clip_checkpoint)
    state=train.read_state(cp,config,t)
    miss=net.load_state_dict(state['branches']['full'],strict=False)
    assert not miss.unexpected_keys and all(k.startswith('visual_encoder.') for k in miss.missing_keys)
    net.restore_task(t)
    net.requires_grad_(False).eval()
    assert not net.r1_bank and all(not p.requires_grad for p in net.parameters())
    return net,digest


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    split=read(SPLITS)
    assert split['n_folds']==7 and split['task_sizes']==list(TASK_SIZES)
    assert split['folds']==read(K7/'folds.json')['folds']
    require_digest(SPLITS,read(PREV/'formal/validation_seal.json')['folds.json'])
    write_identity(ROOT/'folds.json',split)
    digests={}
    for f in range(-1,7):
        digests[name(f)]=[checkpoint(t,f)[2] for t in range(8)]
    write_identity(ROOT/'config.json',dict(CONFIG,checkpoints=digests,
                   split=sha256_file(SPLITS),clip=sha256_file(input_paths().clip_checkpoint)))
    print('Verified 64 checkpoints and seven original-image assignments',flush=True)


def pixels(split):
    if split=='test' and not (ROOT/'validation_seal.json').is_file():
        raise RuntimeError('Test access before validation lock')
    path=BASE/f'pixels/{split}.npy'
    if path.with_suffix('.json').is_file():
        assert path.stat().st_size==read(path.with_suffix('.json'))['size']
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    if split=='train':
        names=read(SPLITS)['all_image_ids']
    else:
        with np.load(original_path(split,0,-1)) as z:
            names=z['image_ids'].tolist()
    ds=OriginalImages(input_paths(),split,np.array([],str),np.array([],bool),False,original_ids=names)
    assert len(ds.names)==len(set(names))
    tf=ds.transforms['full']
    if split=='train':
        rgb=read(PREV/'rgb/index.json')['files']
        fd=os.open(PREV/'rgb/train.rgb',os.O_RDONLY)
    def process(i):
        src=ds.image_root/ds.names[i].partition(':')[2]
        if split=='train':
            offset,length,size=rgb[str(src)]
            im=Image.frombytes('RGB',tuple(size),os.pread(fd,length,offset))
        else:
            with Image.open(src) as photo:
                im=photo.convert('RGB')
        data[i]=tf(im).numpy()
    tmp=path.with_suffix('.tmp')
    data=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(names),3,224,224))
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(process,range(len(names))))
    for i in (0,len(names)//2,len(names)-1):
        np.testing.assert_array_equal(data[i],ds[i][1].numpy())
    if split=='train':
        os.close(fd)
    data.flush()
    del data
    tmp.replace(path)
    write_json(path.with_suffix('.json'),dict(names=ds.names,size=path.stat().st_size))
    print('Canonical pixel cache',split,len(names),flush=True)


class Source:
    def __init__(self,split):
        if split=='test':
            assert (ROOT/'validation_seal.json').is_file()
        self.split=split
        path=BASE/f'pixels/{split}.npy'
        meta=read(path.with_suffix('.json'))
        self.lookup={k:i for i,k in enumerate(meta['names'])}
        self.memory=np.load(path,mmap_mode='r')
        self.table,self.digest=conditions(split)
        self.folds=read(ROOT/'folds.json')

    def roster(self,t):
        s=self.split
        with np.load(original_path(s,t,-1)) as z:
            names,ids=z['image_ids'],z['roster_ids']
            owners=np.repeat(np.arange(len(names)),z['counts'])
            face=z['roster_reliable']
            assert len(owners)==len(ids)
            np.testing.assert_array_equal(names[owners],[p.split('#person=')[0] for p in ids])
            info=dict(names=names,ids=ids,owners=owners,face=face)
            if s=='train':
                sample_ids=z['sample_ids']
                split=self.folds['tasks'][str(t)]
                assert sorted(sample_ids)==sorted(split['all_score_ids'])
                assert sorted(names)==sorted(split['all_image_ids'])
                roster={k:i for i,k in enumerate(ids)}
                rows=np.array([roster[p] for p in sample_ids])
                y=z['targets']
                assert y.shape==(len(rows),TASK_SIZES[t]) and y.any(1).all()
                info.update(rows=rows,targets=y,people=sample_ids)
        crops=np.stack([self.table[p] for p in ids])
        np.testing.assert_array_equal(crops[:,1].any(1),face)
        info['crops']=crops
        return info

    def membership(self,r,t,f):
        use=np.ones(len(r['rows']),bool)
        deliver=np.ones(len(r['ids']),bool)
        if f>=0:
            fold=self.folds['folds'][f]
            local=fold['task_holdouts'][str(t)]
            held=np.isin(r['names'],fold['holdout_images'])
            assert set(r['names'][held])==set(local['holdout_images'])
            deliver=held[r['owners']]
            use=~deliver[r['rows']]
            assert set(r['people'][~use])==set(local['holdout_score_ids'])
            assert use.sum()==local['train_people']
            assert not deliver[r['rows'][use]].any()
        return use,deliver


if __name__=='__main__':
    init()
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['train','val','test'])
    args=parser.parse_args()
    if args.split=='train':
        prepare()
    pixels(args.split)
