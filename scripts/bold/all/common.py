"""Metadata and immutable protocol inputs for all BoLD experiments."""
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache

ROOT = Path('output/bold_all/seed1')
LOG = Path('logs/bold_all/seed1')
DATA = Path('datasets/BoLD/processed/single_v2')
OLD = Path('../multi-lane-main-bold-b5c3/output/bold_b5c3/seed1')
LEARNED = Path('../multi-lane-main-bold-b5c3-learned/output/bold_learned/seed1')
BASE = Path('../CODE_DDP-benchmark-v0.1')
COCO = Path('../CODE_DDP-benchmark-cocoer-ft/pretrained')
BENET = Path('../baseline_sources/benet_official')
CLIP = Path('../CODE_DDP/pretrained/clip/ViT-B-16.pt')
EM = Path('../emotic_benchmark_runs/seed1_42_20261211')
SIZES = {'b5c3':[5]+[3]*7,'b10c4':[10]+[4]*4,'b6c5':[6]+[5]*4,'b8c6':[8]+[6]*3,'joint26':[26]}
COUNTS = {'b5c3':[4060,3577,2369,4089,2105,2158,1152,1239],
          'b10c4':[6987,4235,2152,2978,1569], 'b6c5':[5152,3810,4792,3174,1889],
          'b8c6':[5975,5763,3301,2174], 'joint26':[8969]}
VAL = {'b5c3':[540,798,918,1055,1087,1106,1115,1122], 'b10c4':[916,1055,1090,1115,1122],
       'b6c5':[711,918,1075,1113,1122],'b8c6':[798,1055,1106,1122],'joint26':[1122]}
BASELINES = tuple(json.loads(Path(__file__).with_name('recipes.json').read_text()))
INCREMENTAL = tuple(SIZES)[:-1]
OURS = tuple(SIZES)[1:]
ARMS = ['full']+[f'fold{i}' for i in range(7)]

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1<<20), b''):
            h.update(data)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.part')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)

def recipe(name):
    import yaml
    spec=read(Path(__file__).with_name('recipes.json'))[name]
    assert hashlib.sha256(spec['yaml'].encode()).hexdigest()==spec['sha256']
    return yaml.safe_load(spec['yaml'])

@lru_cache(None)
def records(split):
    if split not in ('train','val'):
        raise ValueError(split)
    path=DATA/'annotations'/f'{split}.jsonl'
    if sha(path)!=read(OLD/'formal/branches/multilane/config.json')[split+'_sha256']:
        raise ValueError('BoLD manifest changed')
    return [json.loads(line) for line in path.read_text().splitlines()]

def spec(p,track):
    import yaml
    d=yaml.safe_load((EM/'configs'/f'{p}_{track}.yaml').read_text())
    assert d['class_order']==read(DATA/'config.json')['class_order']
    assert list(map(len,d['tasks']))==SIZES[p] and sum(d['tasks'],[])==d['class_order']
    d['dataset']='BoLD'
    d['protocol_id']=d['protocol_id'].replace('emotic_', 'bold_')
    return d

def verify():
    import subprocess
    import numpy as np
    config_folds=read(DATA/'config.json')['movie_folds']
    train,val=records('train'),records('val')
    assert len(train)==9222 and len(val)==1153
    assert not set(r['movie_id'] for r in train).intersection(r['movie_id'] for r in val)
    for split,rows in [('train',train),('val',val)]:
        assert len({r['sample_id'] for r in rows})==len(rows)
        for i,r in enumerate(rows):
            assert r['row_index']==i and r['split']==split and r['valid_person']
            assert (DATA/r['image_path']).is_file()
            assert r['target_indices']==[j for j,s in enumerate(r['scores']) if s>=.5]
            assert r['fold']==config_folds.get(r['movie_id'])
    for name in BASELINES:
        assert recipe(name)['method']==name
    for repo,head in read(EM/'commits.json').items():
        assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()==head
    assert sha(CLIP)==read(OLD/'formal/branches/multilane/config.json')['clip_checkpoint_sha256']
    for p,sizes in SIZES.items():
        if p in INCREMENTAL:
            for track in 'AB':
                spec(p,track)
        start=0
        for t,size in enumerate(sizes):
            end=start+size
            take=[r for r in train if set(r['target_indices']).intersection(range(start,end))]
            assert len(take)==COUNTS[p][t]
            assert sum(any(i<end for i in r['target_indices']) for r in val)==VAL[p][t]
            for fold in range(7):
                assert any(r['fold']==fold for r in take)
                for c in range(start,end):
                    assert any(c in r['target_indices'] and r['fold'] not in (fold,(fold+1)%7) for r in take)
            start=end
    with np.load(LEARNED/'val_predictions.npz') as z:
        print('reference',z['scores'].shape,z['variants'])
    print('BoLD roster, source commits, frozen weights and schedules verified',flush=True)

if __name__=='__main__':
    verify()
