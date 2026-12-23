"""B5-C3: average available pre-head features, then apply the scene head once."""
import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, default_collate

from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.runner import compute_metrics, dataset_view, seen_indices, TASK_SIZES
from multi_lane.track_a.r1_crossvit_experiment import read, write, single_thread_worker
from scripts.emotic.run_d9_relation_training import read_state
from scripts.emotic.multilane_mv import SCENE, load_state, native_model, input_paths
from scripts.emotic.multilane_mv_eval import check, fuse, ranking, score, sha256_file

PREV = Path('../multi-lane-main-multilane-mv-b5c3/output/multilane_mv/seed1')
OUT = Path('output/mv_scene_head/seed1')
VIEWS = ('full', 'person', 'face')
METHODS = ('feature_scene', 'probability_mean', 'logit_mean', 'ours')


def feature_mean(scene, body, face, reliable):
    """[people, task lanes, features]. Keep the native norm, no re-normalization."""
    if (scene.ndim != 3 or scene.shape != body.shape or face.shape != scene.shape
            or reliable.dtype != torch.bool or reliable.shape != (len(scene),)):
        raise ValueError('Incompatible features or reliability mask')
    m = reliable[:, None, None]
    return (scene + body + torch.where(m, face, 0.)) / (2. + m.float())


def select_lanes(logits, mask):
    # One lane per category, in the same order as MultiLaneModel.seen_logits.
    if logits.shape[1:] != mask.shape or not torch.all(mask.sum(0) == 1):
        raise ValueError('Invalid seen-class mask')
    return (logits * mask.to(logits.dtype)).sum(1)


def collate(rows):
    # Avoid duplicate evaluation views in shared memory.
    return default_collate([({k: x[k] for k in (*VIEWS, 'evidence_face_reliable')}, y, key)
                            for x, y, key in rows])


def checkpoint_models(t, split):
    seal = read(PREV/'results/validation_seal.json')['config']
    check(SCENE/'config.json', seal['scene_config'])
    cfg = read(SCENE/'config.json')
    assert cfg['branches']['full']['adapter_mode'] == 'disabled' and cfg['seed'] == 1
    ckpt = SCENE/'compact_checkpoints'/f'task{t}.pth'
    meta = read(SCENE/'evaluation'/split/f'task{t}.json')['protocol']
    check(ckpt, meta['checkpoint_sha256'])
    state = read_state(ckpt, cfg, t)['branches']['full']
    full = native_model()
    msg = full.load_state_dict(state, strict=False)
    assert not msg.unexpected_keys and all(k.startswith('visual_encoder.') for k in msg.missing_keys)
    full.restore_task(t)
    models = [full]
    digests = {'full': meta['checkpoint_sha256']}
    for view in VIEWS[1:]:
        folder = PREV/'formal'/view
        ckpt = folder/f'task{t}.pth'
        digests[view] = seal['checkpoints'][f'{view}_{t}']
        check(ckpt, digests[view])
        local = native_model()
        load_state(local, ckpt, t, read(folder/'config.json'))
        models.append(local)
    for model in models:
        model.eval().requires_grad_(False)
        assert model.normalize == 'pre-head' and model.head.in_features == 512
        assert torch.equal(full.task_class_mask, model.task_class_mask)
    return models, digests


def archive(split, name):
    root = PREV/'results'
    seal = read(root/'validation_seal.json' if split == 'val' else root/'test/test_audit.json')
    path = root/split/name
    check(path, seal['files'][name])
    return path


def run_stage(split, t, smoke=False):
    if smoke and split != 'val':
        raise ValueError('Validation smoke only')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    models, digests = checkpoint_models(t, split)
    src = build_joint_source(input_paths(), split)
    data = dataset_view(src, seen_indices(t), include_sample_id=True)
    if smoke:
        data = Subset(data, range(128))
    loader = DataLoader(data, batch_size=64, num_workers=2, prefetch_factor=1,
                        worker_init_fn=single_thread_worker, collate_fn=collate)
    nclass = sum(TASK_SIZES[:t+1])
    mask = models[0].task_class_mask[:t+1, :nclass]
    scene_head = torch.nn.Linear(512, 26)
    scene_head.load_state_dict(models[0].head.state_dict())
    scene_head.requires_grad_(False).eval()
    seen, ys, faces, branch_z, fused_z = [], [], [], [], []
    algebra_error = 0.
    with torch.inference_mode():
        for i, (x, y, ids) in enumerate(loader):
            reliable = x['evidence_face_reliable'].bool().reshape(-1)
            # Replay all three original heads for verification only.
            with torch.autocast('cuda', dtype=torch.float16):
                features = [model.encode_lanes(x[v].cuda(), all_seen_lanes=True)
                            for v, model in zip(VIEWS, models)]
                own = [select_lanes(m.head(h)[:, :, :nclass], mask)
                       for m, h in zip(models, features)]
            branch_z.append(torch.stack(own, dim=-1).float().cpu())
            hs = [h.float().cpu() for h in features]
            assert all(h.shape == (len(ids), t+1, 512) for h in hs)
            # Primary readout. Never feed local classifiers' logits into this branch.
            mean = feature_mean(*hs, reliable)
            pred = scene_head(mean)
            fused_z.append(select_lanes(pred[:, :, :nclass], mask.cpu()))
            # Affine sanity check with the SAME scene head on every input.
            same_head = feature_mean(*(scene_head(h) for h in hs), reliable)
            algebra_error = max(algebra_error, (pred - same_head).abs().max().item())
            torch.testing.assert_close(pred, same_head, atol=3e-5, rtol=1e-5)
            seen.extend(ids)
            ys.append(y)
            faces.append(reliable)
            if i % 20 == 0:
                print(split, t, len(seen), 'of', len(data), flush=True)
    old = archive(split, f'task{t}.npz')
    ids = np.asarray(seen)
    y = torch.cat(ys).numpy()
    usable = torch.cat(faces).numpy()
    z = torch.cat(fused_z).numpy()
    raw = torch.cat(branch_z).numpy()
    assert np.isfinite(z).all() and np.isfinite(raw).all() and len(set(seen)) == len(ids)
    with np.load(old) as a:
        if not smoke:
            assert len(ids) == len(a['ids'])
        for k, v in [('ids',ids), ('y',y), ('mask',usable)]:
            np.testing.assert_array_equal(v, a[k][:len(ids)])
        ref = a['branch_logits'][:len(ids)]
        err = np.abs(raw-ref).max((0,1))
        print('max logit difference vs archived',err.tolist(),flush=True)
        np.testing.assert_array_equal(raw,ref)
        probs = np.stack([torch.from_numpy(raw[:, :, k].copy()).sigmoid().numpy() for k in range(3)], axis=2)
        old_mean = fuse(probs, usable, [1/3]*3)
        np.testing.assert_array_equal(old_mean,a['mean'][:len(ids)])
    out = OUT/('smoke' if smoke else split)
    out.mkdir(parents=True, exist_ok=True)
    path = out/f'task{t}.npz'
    np.savez_compressed(path,ids=ids,y=y,mask=usable,feature_scene=z,
                        logit_mean=fuse(raw,usable,[1/3]*3),probability_mean=old_mean)
    meta = dict(stage=t+1,split=split,people=len(ids),classes=nclass,faces=int(usable.sum()),
                checkpoint_sha256=digests,source_sha256=sha256_file(old),sha256=sha256_file(path),
                native_max_abs_err=err.tolist(),same_head_max_abs_err=algebra_error,
                commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    write(path.with_suffix('.json'),meta)
    print(meta,flush=True)


def table(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(split):
    out = OUT/split
    stages = []
    old_report = read(archive(split, 'metrics.json'))['summary']
    for t in range(8):
        path = out/f'task{t}.npz'
        meta = read(path.with_suffix('.json'))
        check(path, meta['sha256'])
        with np.load(path) as a, np.load(archive(split, path.name)) as old:
            ids, y, reliable = a['ids'], a['y'], a['mask']
            # Main and mean-logit scores use native logits for ranking, sigmoid for AP.
            z = {k:a[k] for k in METHODS[:-1]}
            p = {k:torch.from_numpy(z[k]).sigmoid().numpy() for k in ('feature_scene', 'logit_mean')}
            p.update(probability_mean=z['probability_mean'],ours=old['ours'])
            row = dict(stage=t+1,classes=y.shape[1],people=len(ids),reliable=int(reliable.sum()))
            for k in METHODS:
                row[k] = score(p[k], y)
                official = compute_metrics(t,torch.from_numpy(p[k]),torch.from_numpy(y),.5).mAP
                np.testing.assert_allclose(row[k],official,atol=1e-9,rtol=0)
            stages.append(row)
    images, acc, pairs = ranking(ids,y,z)
    expected = {'val':(2397,1460,519,4408),'test':(5368,3261,1185,9751)}
    assert (len(ids),int(reliable.sum()),len(images),pairs) == expected[split]
    with np.load(archive(split, 'ranks.npz')) as old:
        np.testing.assert_array_equal(images,old['images'])
        columns = list(old['methods'])
        np.testing.assert_array_equal(acc[:,1],old['scores'][:,columns.index('mean')])
        acc = np.column_stack((acc,old['scores'][:,columns.index('ours')]))
    rows = [dict(split=split,method=k,Last=stages[-1][k],Avg=np.mean([s[k] for s in stages]),
                 Ranking=acc[:,j].mean()) for j,k in enumerate(METHODS)]
    for j,key in [(1,'mean'),(3,'ours')]:
        for metric in ('Last','Avg','Ranking'):
            np.testing.assert_allclose(rows[j][metric],old_report[key][metric],atol=1e-8,rtol=0)
    table(out/'stages.csv',stages)
    np.savez_compressed(out/'ranks.npz',images=images,scores=acc,methods=METHODS)
    write(out/'summary.json',dict(rows=rows,images=len(images),pairs=pairs))
    print(rows)
    if split=='test':
        table(OUT/'summary.csv', read(OUT/'val/summary.json')['rows']+rows)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=['val','test'])
    parser.add_argument('stage',type=int,choices=range(8),nargs='?')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.stage is None:
        summarize(args.split)
    else:
        run_stage(args.split,args.stage,args.smoke)
