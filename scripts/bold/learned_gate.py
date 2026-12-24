"""B5-C3 TRAIN-only gate hyperparameter search on eight GPUs."""
import argparse
from itertools import product
from time import monotonic

import numpy as np
import torch
from scripts.bold.learned import (
    FOLDS, TASKS, PAIRS, GATES, BASE_GATE, STOPS, file, locked, fold_data,
    init, pure, trajectory, predict, adjust, sha256_file, lock_file, save_npz, worker_init)


def assignments(rank):
    # Round robin across tasks. All cards receive a mix of short and long folds.
    pairs = list(product(TASKS,FOLDS))
    return pairs[rank::8][::-1]


def gate_job(task, fold, pair, smoke=False):
    start = monotonic()
    dest = file("gate",task,fold)
    digest = sha256_file(lock_file("text"))
    if not smoke and dest.exists():
        with np.load(dest) as prev:
            assert str(prev["lock"]) == digest
            np.testing.assert_array_equal(prev["grid"], GATES)
        return
    heads, pca, train, targets, rows, q = fold_data(task,fold)
    with np.load(file("text",task,fold)) as replay:
        np.testing.assert_array_equal(replay["ids"],rows.sample_ids)
        np.testing.assert_array_equal(replay["grid"], PAIRS)
        ref = replay["scores"][PAIRS.index(pair)]
    validation = adjust(rows, heads, init(heads,pca), q, pair)
    train, y, test = pure(train,"cuda"), targets.cuda(), pure(validation,"cuda")
    grid = [BASE_GATE] if smoke else GATES
    outputs = {}
    for width,hidden,lr in dict.fromkeys(g[:3] for g in grid):
        model = init(heads,pca,width,hidden).cuda()
        model.mask_first = True
        stops = (100,) if smoke else STOPS
        for n, loss in trajectory(model, train, y, lr, stops):
            z = predict(model,test)
            outputs[width,hidden,lr,n] = z.cpu().numpy()
        del model
    scores = np.stack([outputs[g] for g in grid])
    assert np.isfinite(scores).all()
    base = outputs[BASE_GATE]
    error = np.max(np.abs(base-ref))
    np.testing.assert_allclose(base,ref,atol=2e-6,rtol=0)
    if not smoke:
        save_npz(dest, ids=rows.sample_ids, scores=scores, grid=np.asarray(grid),
                 targets=rows.targets.numpy(), alpha=np.array(1.), lock=np.asarray(digest),
                 mask_first=np.asarray(True),cpu_max_abs=np.array(error))
    print("gate",task,fold,len(grid),"cpu_max_abs",error,"seconds",round(monotonic()-start,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--rank",type=int,choices=range(8))
    args=p.parse_args()
    worker_init()
    pair=locked("text")
    assert len(set(job for rank in range(8) for job in assignments(rank)))==56
    if args.smoke:
        # Check gradients for ordinary masks and saturating Face logits.
        from scripts.bold.learned import build, readout
        torch.manual_seed(1)
        for ext in (False, True):
            heads = (np.random.default_rng(1).normal(size=(3,3,512)),np.zeros((3,3)))
            model = build(heads)
            from types import SimpleNamespace
            x = SimpleNamespace(score_inverse=torch.tensor([0,0,1,2]),
                                aligned=torch.randn(4,3,512,dtype=torch.float64),
                                score_reliable=torch.tensor([True,False,False,True]))
            with torch.no_grad():
                model.network[-1].weight.normal_(std=.05)
                if ext:
                    model.network[-1].bias[512:].fill_(900.)
            inp = torch.randn(3,97,dtype=torch.float64)
            model.mask_first = False
            ref = readout(model,x,inp)
            model.mask_first = True
            new = readout(model,x,inp)
            params = list(model.network.parameters())
            grads = torch.autograd.grad(new.sum(),params)
            assert all(torch.isfinite(a).all() for a in grads)
            assert torch.isfinite(new).all()
            if not ext:
                torch.testing.assert_close(new,ref,rtol=1e-10,atol=1e-10)
                for a,b in zip(grads, torch.autograd.grad(ref.sum(),params)):
                    torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-10)
            else:
                assert not torch.isfinite(ref).all()
        print("Verified mask-first logits, gradients and extreme-logit stability",flush=True)
        gate_job(0,0,pair,True)
    else:
        for task,fold in assignments(args.rank):
            gate_job(task,fold,pair)
