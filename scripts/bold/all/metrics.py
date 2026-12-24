import numpy as np
from .common import SIZES, VAL, OLD, LEARNED, ROOT, records, write


def stage(p,t,scores,ids,targets,smoke=False):
    from scripts.bold.report import replay
    width=sum(SIZES[p][:t+1])
    rows=records('val')
    if smoke:
        rows=rows[:len(ids)]
    np.testing.assert_array_equal(ids,[r['sample_id'] for r in rows])
    y=np.array([[i in r['target_indices'] for i in range(width)] for r in rows])
    np.testing.assert_array_equal(y,targets)
    assert scores.shape==y.shape and np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1
    active=y.any(1)
    if not smoke:
        assert int(active.sum())==VAL[p][t]
    out={}
    for name,mask in [('cumulative',active),('all_val',np.ones(len(rows),bool))]:
        out[name]=dict(zip(['mAP','cF1','oF1'],replay(scores[mask],y[mask])),samples=int(mask.sum()),seen_classes=width)
    return out


def summary(stages):
    return {g:dict(stages=[s[g] for s in stages],summary=dict(stages[-1][g],
            average_mAP=float(np.mean([s[g]['mAP'] for s in stages])))) for g in ('cumulative','all_val')}


def reuse():
    with np.load(LEARNED/'val_predictions.npz') as z:
        ours=z['scores'][z['variants'].tolist().index('correction')]
        ids=z['ids']
        targets=z['targets']
    for m,expected in [('multi_lane',[17.0129,18.6231,28.2007,23.6910]),('ours',[20.4058,22.1866,29.2691,27.8828])]:
        stages=[]
        for t in range(8):
            n=5+3*t
            with np.load(OLD/f'formal/branches/multilane/val/task{t}.npz') as z:
                args=(z['scores'],z['ids'],z['targets']) if m=='multi_lane' else (ours[:,:n],ids,targets[:,:n])
                stages.append(stage('b5c3',t,*args))
        out=summary(stages)
        row=out['cumulative']['summary']
        print(m,row,flush=True)
        np.testing.assert_allclose([row[k] for k in ['mAP','cF1','oF1','average_mAP']],expected,atol=.001,rtol=0)
        out['source']=str(OLD/'formal/branches/multilane/val' if m=='multi_lane' else LEARNED/'val_predictions.npz#correction')
        write(ROOT/'formal'/'b5c3'/m/'metrics.json',out)


if __name__=='__main__':
    reuse()
