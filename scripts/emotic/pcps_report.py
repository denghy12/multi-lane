"""Seal paired validation outputs, then quantify uncertainty and show actual block-10 weights."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic.pcps_capture import ROOT, path_for, checked, read, sha256_file, store, write_json
from scripts.emotic.pcps_eval import groups, batch_map, report

LOCK=ROOT/'validation_seal.json'


def identity():
    inputs=[ROOT/'folds.json',ROOT/'predictions/val/prefix8.json']
    for t in range(8):
        files=[ROOT/f'fit/task{t}.pt',ROOT/f'predictions/val/task{t}.npz',path_for('val',t,-1)]
        inputs.extend(files)
        for p in files:
            checked(p)
            inputs.append(p.with_suffix('.json'))
        for f in range(-1,7):
            inputs.append(path_for('train',t,f).with_suffix('.json'))
    return {str(p.relative_to(ROOT)):sha256_file(p) for p in inputs}


def seal():
    if LOCK.exists():
        assert read(LOCK)==identity()
        return
    cost={}
    for arm in ['full',*(f'fold{i}' for i in range(7))]:
        base=ROOT/'branches'/arm
        assert read(base/'training_complete.json')['tasks']==8
        hist=[row for t in range(8) for row in read(base/f'history/task{t}.json')['epochs']]
        assert len(hist)==240 and not any(r['skipped'] for r in hist)
        assert sum(r['updates'] for r in hist)==13950
        cost[arm]=dict(seconds=sum(h['seconds'] for h in hist),
                       peak_mib=max(h['peak_allocated_mib'] for h in hist),
                       updates=sum(h['updates'] for h in hist),
                       retries=sum(h['fp32_retries'] for h in hist))
    write_json(ROOT/'training_cost.json',cost)
    assert (ROOT/'diagnostic/val/prefix8.json').exists()
    write_json(LOCK,identity())


def data(split):
    parts={k:[] for k in ('E','F')}
    for t in range(8):
        path=ROOT/f'predictions/{split}/task{t}.npz'
        with np.load(path) as x:
            if not t:
                images,labels=x['images'],x['targets']
            for k,v in parts.items():
                v.append(x[k])
    return images,labels,np.stack([np.concatenate(v,1) for v in parts.values()])


def bootstrap_worker(job):
    split,chunk=job
    images,y,z=data(split)
    people=list(groups(images).values())
    rng=np.random.default_rng(81217+chunk)
    out=np.empty((100,8))
    prefix=np.cumsum(TASK_SIZES)
    # One image draw for all methods and stages.
    for m in range(100):
        rows=np.asarray([i for group in rng.integers(len(people),size=len(people)) for i in people[group]])
        for t,n in enumerate(prefix):
            sel=rows[y[rows,:n].any(1)]
            a,b=batch_map(z[:,sel,:n],y[sel,:n])
            out[m,t]=b-a
    return out


def diagnostics(split):
    with ProcessPoolExecutor(max_workers=8) as pool:
        deltas=np.concatenate(list(pool.map(bootstrap_worker,[(split,i) for i in range(20)])))
    ci=dict(draws=len(deltas),final=np.percentile(deltas[:,-1],[2.5,97.5]).tolist(),
            average=np.percentile(deltas.mean(1),[2.5,97.5]).tolist())
    directory=ROOT/'predictions'/split
    store(directory/'bootstrap.npz',ci,delta=deltas)
    record=read(directory/'prefix8.json')
    rows=record['stages'][-1]
    text=['# EMOTIC B5-C3 · Seed 1 · '+split,'',
          '| Method | Last mAP | Avg. mAP | cF1 | oF1 | Same-image ranking |',
          '|---|---:|---:|---:|---:|---:|']
    for k,v in record['methods'].items():
        if k in rows['metrics']:
            last=rows['metrics'][k]
            text.append(f"| {k} | {v['final_mAP']:.4f} | {v['average_mAP']:.4f} | {last['cF1']:.2f} | {last['oF1']:.2f} | {rows['rank'][k]['accuracy']:.2f} |")
    text.extend(['','## Paired changes in mAP points','','| Contrast | Last | Stage mean |','|---|---:|---:|'])
    for k,v in record['methods'].items():
        if '-' in k:
            text.append(f"| {k} | {v['final_mAP']:+.4f} | {v['average_mAP']:+.4f} |")
    text.extend(['',f"F minus E, paired 95% image bootstrap intervals from {len(deltas)} draws",
                 f"- Last mAP [{ci['final'][0]:.3f}, {ci['final'][1]:.3f}]",
                 f"- Stage mean [{ci['average'][0]:.3f}, {ci['average'][1]:.3f}]",
                 '', '## Matched-person ranking', '', '| Condition | Pairs | Accuracy |','|---|---:|---:|'])
    for k in ('RawOld','RawPCPS','raw_swapped','RawZero','E','F','swap','swap_fixed','Zero'):
        row=rows['matched'][k]
        text.append(f"| {k} | {row['pairs']} | {row['accuracy']:.3f} |")
    text.extend(['', 'Fixed logit weights in scene, body, face order, without / with a reliable face',
                 str(record['fixed_weights']), '', '## Stage-wise mAP', '',
                 '| Stage | E | F | F minus E | Raw scene | PCPS scene | Fixed old | Fixed PCPS |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in record['stages']:
        v=row['metrics']
        a,b=v['E']['mAP'],v['F']['mAP']
        numbers=[a,b,b-a]+[v[m]['mAP'] for m in ('RawOld','RawPCPS','FixedOld','FixedPCPS')]
        text.append('| '+str(row['task']+1)+' | '+' | '.join(f'{val:.4f}' for val in numbers)+' |')
    (directory/'summary.md').write_text('\n'.join(text)+'\n')
    print('Finished',split,ci,flush=True)


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.emotic.pcps_capture import OriginalImages, input_paths
    # First fixed eligible pairs by image ID, no selection by score or attention.
    with np.load(ROOT/'predictions/val/task3.npz') as p:
        names,labels,ids,pairs=p['images'],p['targets'],p['ids'],p['pairs']
    picks={}
    for i,j in pairs:
        if (labels[i,11:14]!=labels[j,11:14]).any():
            picks.setdefault(names[i],(i,j))
    chosen=sorted(picks)[:4]
    ds=OriginalImages(input_paths(),'val',np.array([],str),np.array([],bool),False,original_ids=chosen)
    with np.load(path_for('val',3,-1)) as d:
        loc={p:i for i,p in enumerate(d['ids'])}
        att=d['attention'][:,:,1:].mean(1).reshape(-1,14,14)
        off=d['baseline_attention'][:,:,1:].mean(1).reshape(-1,14,14)
    mean=np.array([.48145466,.4578275,.40821073])
    std=np.array([.26862954,.26130258,.27577711])
    def rgb(x):
        return np.clip(x.permute(1,2,0).numpy()*std+mean,0,1)
    fig,axes=plt.subplots(len(chosen),6,figsize=(12,len(chosen)*2.3),squeeze=False,layout='constrained')
    for row,image in enumerate(ds.names):
        _,scene,body,_,_=ds[row]
        a,b=(ids[p] for p in picks[image])
        i,j=loc[a],loc[b]
        k,l=ds.sample_ids.index(a)-ds.rows[row].start,ds.sample_ids.index(b)-ds.rows[row].start
        vals=[rgb(scene),rgb(body[k]),rgb(body[l]),off[i],att[i],att[j]]
        limit=max(v.max() for v in vals[3:])
        for col,(ax,v) in enumerate(zip(axes[row],vals)):
            if col<3:
                ax.imshow(v)
            else:
                ax.imshow(v,vmin=0,vmax=limit,cmap='magma',interpolation='nearest')
            ax.axis('off')
            if not row:
                ax.set_title(['Scene','Person A','Person B','Offset off','PCPS A','PCPS B'][col])
    fig.suptitle('Validation · Stage 4 · Block 10 · Mean over 10 selectors · Shared scale per row')
    fig.savefig(ROOT/'predictions/val/selector_maps.png',dpi=200)
    plt.close(fig)


if __name__=='__main__':
    action=sys.argv[1]
    if action=='seal':
        seal()
    elif action=='test':
        assert read(LOCK)==identity()
        report('test',7)
    elif action=='plot':
        plot()
    else:
        diagnostics(action.split('_')[-1])
