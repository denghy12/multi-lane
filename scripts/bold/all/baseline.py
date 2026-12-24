"""Run archived benchmark methods with a BoLD person-level dataset view."""
import dataclasses
import fcntl
import hashlib
import random
import sys
import time
import numpy as np
import torch
import yaml
from .common import (BASE, BENET, CLIP, COCO, EM, DATA, ROOT, SIZES, COUNTS, Path,
                     records, recipe, spec, write, read)
from .metrics import stage, summary

NAMES=dict(finetune='SequentialFineTuning',lwf='LearningWithoutForgetting',ewc='ElasticWeightConsolidation',
           krt='KRTBenchmark',csc='CSCBenchmark',multi_lane='MultiLaneBenchmark',l3a='L3ABenchmark',
           agcn='AGCNBenchmark',er='ERBenchmark',prs='PRSBenchmark',derpp='DERPPBenchmark',
           benet_ft='BENetFTBenchmark',emot_net_ft='EMOTNetFTBenchmark',emot_net_ccim_ft='EMOTNetCCIMFTBenchmark',
           emotionclip_ft='EmotionCLIPFTBenchmark',cocoer_ft='CocoERFTBenchmark')


def source(cls,split,classes,mode,transform):
    rows=records(split)
    ds=object.__new__(cls)
    ds.train=split=='train'
    ds.classes=list(classes)
    ds.transform=transform
    ds.input_mode=mode
    ds.file_paths=[str(DATA/r['image_path']) for r in rows]
    ds.targets=[r['target_indices'] for r in rows]
    ds.body_bboxes=[r['body_bbox'] for r in rows]
    ds.sample_ids=ds.sample_keys=[r['sample_id'] for r in rows]
    return ds


def make(R,protocol,m,p,out,mode):
    kwargs=dict(device='cuda')
    if m=='benet_ft':
        kwargs.update(source_root=BENET,pretrained_weights=BENET/'models/pytorch/pose_coco/pose_higher_hrnet_w32_512.pth')
    elif m.startswith('emot_net'):
        kwargs.update(native_initialization_path=BASE/'pretrained/emot_net/emot_net_native_init_v0.1.pth')
        if m=='emot_net_ccim_ft':
            kwargs.update(tower_model_parallel=True,ccim_dictionary_path=ROOT/'assets'/f'{p}_ccim.pth')
    elif m=='emotionclip_ft':
        kwargs.update(checkpoint_path=BASE/'pretrained/emotionclip/emotionclip_official.pt')
    elif m=='cocoer_ft':
        kwargs.update(resnet50_initialization_path=COCO/'cocoer/resnet50_imagenet1k_v1.pth',
                      clip_rn50_path=COCO/'clip/RN50.pt',head_box_cache_path=ROOT/'assets/heads.json')
    else:
        kwargs.update(clip_model_path=CLIP)
        if m=='agcn':
            kwargs.update(class_embedding_path=BASE/'pretrained/agcn/emotic_glove_6b_300d.json')
        if m=='ewc':
            kwargs.update(option_overrides={'ewc_lambda':1000000.0})
        if m in ('er','prs','derpp'):
            suffix='_derpp' if m=='derpp' else ''
            raw=yaml.safe_load((EM/f'configs/{p}_replay{suffix}.yaml').read_text())
            raw.update(protocol_id=protocol.protocol_id,contract_id=raw['contract_id'].replace('emotic_','bold_'))
            write(out/'contract.yaml',raw)
            kwargs.update(memory_contract_path=out/'contract.yaml')
    threads=torch.get_num_threads()
    try:
        if m=='multi_lane':
            torch.set_num_threads(72)  # match the archived BoLD initialization exactly
        method=getattr(R,NAMES[m]+'Method')(protocol,**kwargs)
    finally:
        if m=='multi_lane':
            torch.set_num_threads(threads)
    if m=='cocoer_ft':
        from src.helper_functions.emotic_loader import CocoERGPUTransforms
        heads=read(kwargs['head_box_cache_path'])['heads']
        transforms=[CocoERGPUTransforms(head_boxes=heads,train=x) for x in [True,False]]
    else:
        key=dict(full='legacy_emotic',body_context='emot_net',image_bbox_mask='emotionclip',benet_views='benet')[mode]
        transforms=getattr(R,'_'+key+'_transforms')()
    return method,transforms


def run(m,p,mode):
    probe=mode.startswith('probe_')
    smoke=mode!='formal'
    assert (mode in ('formal','smoke') or probe) and not (m=='multi_lane' and p=='b5c3' and not smoke)
    out=ROOT/mode/p/m
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'metrics.json').exists():
        return
    repo={'benet_ft':'benet-ft','cocoer_ft':'cocoer-gpu-preprocess'}.get(m,'v0.1')
    sys.path.insert(0,str(Path('../CODE_DDP-benchmark-'+repo).resolve()))
    from benchmarks.emotic_mlcil import runner as R, data_module as dm
    cfg=recipe(m)
    inputs=cfg['input_mode']
    protocol=R.BenchmarkProtocol.from_dict(spec(p,'A' if inputs=='full' else 'B')).with_seed(1)
    method,transforms=make(R,protocol,m,p,out,inputs)
    actual=dataclasses.asdict(method.options)
    if m=='prs':
        actual.update(dataclasses.asdict(method.replay_options))
    if m=='derpp':
        actual.update({'derpp_'+k:v for k,v in dataclasses.asdict(method.derpp_options).items()})
    for k,v in cfg['options'].items():
        if isinstance(actual.get(k),tuple):
            actual[k]=list(actual[k])
        assert actual.get(k)==v,(m,k,actual.get(k),v)
    if smoke:
        epochs={k:1 for k in actual if k.endswith('epochs') and isinstance(actual[k],int)}
        method.options=dataclasses.replace(method.options,**epochs)
    runner=R.BenchmarkRunner(protocol,None,method,None)
    sources={s:source(dm.EMOTIC,s,protocol.class_order,inputs,tr) for s,tr in zip(('train','val'),transforms)}
    write(out/'config.json',dict(protocol=protocol.protocol_id,seed=1,mode=mode,recipe=cfg,
                                 effective=dataclasses.asdict(method.options),source=repo))

    def loader(t,split,report=False):
        data=sources[split]
        active=protocol.seen_class_indices(t) if report else protocol.current_class_indices(t)
        train=split=='train'
        idx=[i for i,y in enumerate(data.targets) if report or set(active).intersection(y)]
        if train:
            assert len(idx)==COUNTS[p][t]
        batch=cfg['train_batch_size' if train else 'eval_batch_size']
        if smoke:
            limit=max(4*batch,256 if m in ['er','derpp','prs'] else 64) if train else 64
            if probe:
                limit=20*batch if train else 128
            idx=idx[:limit]
        view=dm._ProtocolDatasetView(data,idx,data.sample_ids,active,26,protocol.class_order_hash,split,report)
        kw={'prefetch_factor':1} if cfg['workers'] else {}
        raw=torch.utils.data.DataLoader(view,batch_size=batch,shuffle=train,num_workers=cfg['workers'],
            collate_fn=dm._collate_evaluation if report else dm._collate_train,**kw)
        return raw if report else dm.MethodDataLoader(raw)

    stages=[]
    started=False
    count=min(2,len(SIZES[p])) if smoke else len(SIZES[p])
    for t in range(count):
        prefix=out/f'task{t}'
        if prefix.with_suffix('.json').exists():
            stages.append(read(prefix.with_suffix('.json')))
            continue
        if t and (smoke or not started):
            prev=out/f'task{t-1}'
            method.load_checkpoint(prev.with_suffix('.pth'))
            a,b,c,d=torch.load(prev.with_suffix('.rng'))
            random.setstate(a)
            np.random.set_state(b)
            torch.set_rng_state(c)
            torch.cuda.set_rng_state_all(d)
            print('restored task',t-1,flush=True)
        started=True
        start=time.monotonic()
        print(time.ctime(),m,p,mode,t,'begin',flush=True)
        method.begin_task(runner.task_context(t))
        if m=='multi_lane' and t==0:
            params=[x for x in method.model.parameters() if x.requires_grad]
            digest=hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes() for x in params)).hexdigest()
            write(out/'initial.json',dict(sha256=digest,initialization_threads=72))
        if probe:
            from .packing import barrier
            barrier(mode,m,t)
        start_compute=time.monotonic()
        method.train_task(loader(t,'train'),loader(t,'val'))
        if probe:
            torch.cuda.synchronize()
        compute=time.monotonic()-start_compute
        pred=method.predict_scores(loader(t,'val',True))
        scores,ids,targets=pred.scores.cpu().numpy(),np.asarray(pred.sample_ids),pred.targets.cpu().numpy()
        result=stage(p,t,scores,ids,targets,smoke)
        np.savez_compressed(prefix.with_suffix('.npz'),scores=scores,ids=ids,targets=targets)
        write(prefix.with_suffix('.history.json'),[dict(row) for row in method.training_log_records()])
        method.save_checkpoint(prefix.with_suffix('.pth'))
        method.end_task()
        torch.save((random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all()),prefix.with_suffix('.rng'))
        result['compute_seconds']=compute
        result['seconds']=time.monotonic()-start
        result['memory_MiB']=[torch.cuda.max_memory_allocated(i)//2**20 for i in range(torch.cuda.device_count())]
        write(prefix.with_suffix('.json'),result)
        stages.append(result)
        print(time.ctime(),m,p,mode,t,result,flush=True)
        if smoke and t==0:
            del runner,method
            method,_=make(R,protocol,m,p,out,inputs)
            method.options=dataclasses.replace(method.options,**epochs)
            runner=R.BenchmarkRunner(protocol,None,method,None)
    write(out/'metrics.json',summary(stages))


if __name__=='__main__':
    run(*sys.argv[1:])
