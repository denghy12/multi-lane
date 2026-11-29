"""Run the same eight fitted heads on either set of frozen branches."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.runner import TASK_SIZES
from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_attention_capture import CFG, OLD, OUT
from scripts.emotic.d9_attention_fit import (METHODS, SOURCES, attention, direction, predict,
                                             scores, summarize_direction)
from scripts.emotic.d9_summary_eight import canonical_fixed
from scripts.emotic.d9_summary_readout import group_mean_scores, permutation, metrics, save_npz
from scripts.emotic.d9_task_patch_extract import load_features
from scripts.emotic.d9_task_patch_readout import mix_heads
from scripts.emotic.evaluate_d9_relation import write_json

TRIALS = 20
ORDER = ('fixed', 'initial', *METHODS)


def file_hashes(files):
    return {str(p):sha256_file(p) for p in files}


def fit_files():
    return [OUT/'fits'/f'task{i}.pt' for i in range(8)]


def check_seal():
    seal = read(OUT/'validation_seal.json')
    for p,h in seal['hashes'].items():
        require_digest(Path(p),h)


@torch.inference_mode()
def evaluate(name,split,task):
    if split=='test':
        check_seal()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    src = OUT/name
    path = src/split/f'task{task}.npz'
    locks = read(src/'val'/f'task{task}.json')['mean_scores'] if split=='test' else {}
    images = {}
    allscores = {m:[] for m in METHODS}
    means = {m:[] for m in METHODS}
    attention_swaps = [[] for _ in range(TRIALS)]
    head_diagnostics = {}
    for h in range(task+1):
        stage=load_features(CFG,name,OLD/name,split,task,h)
        if h==0:
            base = stage.base
            amap = attention(name,split,task,base)
            rng = np.random.default_rng(20261129)
            donors = [permutation(base,rng) for _ in range(TRIALS)]
            fixed = canonical_fixed(Path(CFG['sources'][name]['path']),Path(CFG['cache'])/name/'features',split,task,base)
        else:
            np.testing.assert_array_equal(stage.base.ids,base.ids)
            np.testing.assert_array_equal(stage.base.person_ids,base.person_ids)
        fit_path = fit_files()[h]
        require_digest(fit_path,read(fit_path.with_suffix('.json'))['fit_sha256'])
        state = torch.load(fit_path,map_location='cpu')
        a = amap[:,h]
        start = sum(TASK_SIZES[:h])
        head_base = replace(base, targets=base.targets[:,start:start+TASK_SIZES[h]],
                            logits=base.logits[:,start:start+TASK_SIZES[h]])
        gap = direction(head_base,state['common']['bias']).numpy()
        for method in METHODS:
            s = predict(method,stage,a,state[method])
            if not torch.all(s[:,0]==1) or s[:,1:].min()<-.500001 or s[:,1:].max()>.250001:
                raise ValueError('Scores outside declared range')
            allscores[method].append(s)
            key=f'{method}/{h}'
            mean,lock=group_mean_scores(s,base,locks[key] if split=='test' else None)
            images[key]=lock
            means[method].append(mean)
            if method!='common':
                change=(s-allscores['common'][-1])[:,1:].numpy()
                head_diagnostics[key]=summarize_direction(change,gap,base)
        for trial,ids in enumerate(donors):
            attention_swaps[trial].append(predict('attention',stage,a[ids],state['attention']))
        del stage
    raw = torch.zeros(len(base.ids),2)
    outputs=dict(fixed=fixed, initial=mix_heads(base,scores(raw)[:,None,:].expand(-1,task+1,-1),'own'))
    arrays={}
    control={}
    for method in METHODS:
        s = torch.stack(allscores[method],1)
        arrays['scores_'+method]=s.numpy()
        outputs[method]=mix_heads(base,s,'own')
        outputs['mean_'+method]=mix_heads(base,torch.stack(means[method],1),'own')
        values=[metrics(mix_heads(base,s[ids],'own'),base.targets)['mAP'] for ids in donors]
        control[method]=dict(swapped_mAP=values)
    swapped=[mix_heads(base,torch.stack(s,1),'own') for s in attention_swaps]
    outputs['attention_swap0']=swapped[0]
    control['attention']['attention_only_swapped_mAP']=[metrics(z,base.targets)['mAP'] for z in swapped]
    result={m:metrics(z,base.targets) for m,z in outputs.items()}
    ref=read(OLD/name/f'{split}_results.json')['stages'][task]['metrics']
    for method in ('fixed','initial'):
        prior = ref[method]['all']['mAP']
        if abs(prior-result[method]['mAP'])>1e-7:
            raise ValueError(f'{name}/{split}/{task}/{method} baseline drift: {prior}, {result[method]}')
    save_npz(path,image_ids=base.ids,person_ids=base.person_ids,targets=base.targets.numpy(),
             inverse=base.inverse.numpy(),reliable=base.reliable.numpy(),**arrays,
             **{m:z.numpy() for m,z in outputs.items()})
    write_json(path.with_suffix('.json'),dict(task=task,source=name,split=split,mean_scores=images,
               metrics=result,controls=control,direction=head_diagnostics,images=len(base.ids),
               people=len(base.person_ids),predictions_sha256=sha256_file(path)))
    print(name,split,task,{m:round(result[m]['mAP'],4) for m in ORDER},flush=True)


def aggregate(split):
    report = {}
    files = []
    for name in SOURCES:
        paths = [OUT/name/split/f'task{i}.json' for i in range(8)]
        files.extend(paths)
        rows = [read(p) for p in paths]
        for i,(row,p) in enumerate(zip(rows,paths)):
            if (row['task'],row['source'],row['split'])!=(i,name,split):
                raise ValueError('Wrong stage')
            require_digest(p.with_suffix('.npz'),row['predictions_sha256'])
        series={m:[r['metrics'][m]['mAP'] for r in rows] for m in rows[0]['metrics']}
        for m in METHODS:
            series['swap_'+m]=[np.mean(r['controls'][m]['swapped_mAP']) for r in rows]
        series['attention_only_swap_mean']=[np.mean(r['controls']['attention']['attention_only_swapped_mAP']) for r in rows]
        report[name]={m:dict(stages=list(x),final=x[-1],average=float(np.mean(x))) for m,x in series.items()}
    for i in range(8):
        with np.load(OUT/SOURCES[0]/split/f'task{i}.npz') as a,np.load(OUT/SOURCES[1]/split/f'task{i}.npz') as b:
            for key in ('image_ids','person_ids','inverse','reliable','targets'):
                np.testing.assert_array_equal(a[key],b[key])
    file=OUT/f'{split}_summary.json'
    write_json(file,report)
    if split=='val':
        chosen={n:max(METHODS,key=lambda m:(report[n][m]['average'],report[n][m]['final'])) for n in SOURCES}
        write_json(OUT/'validation_seal.json',dict(selection=chosen,rule='Val average then final then declared order',
                   hashes=file_hashes([*fit_files(),*files,file,Path(__file__),Path('scripts/emotic/d9_attention_fit.py')])))
    else:
        check_seal()
        write_json(OUT/'complete.json',dict(hashes=file_hashes([file,OUT/'validation_seal.json',*files]),
                   original_target=[33.1770,40.2083]))
    print(split,{n:{m:[round(report[n][m][k],4) for k in ('final','average')] for m in ORDER} for n in SOURCES},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split', choices=('val','test'))
    p.add_argument('--source', choices=SOURCES)
    p.add_argument('--task', type=int, choices=range(8))
    args=p.parse_args()
    if args.source is None and args.task is None:
        aggregate(args.split)
    elif args.source is not None and args.task is not None:
        evaluate(args.source,args.split,args.task)
    else:
        p.error('Supply both source and task for stage evaluation')
