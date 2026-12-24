"""Detached seed-1 queue. Existing workers survive dispatcher restarts."""
import csv
import fcntl
import os
import shlex
import shutil
import subprocess
import time
from .common import (ROOT,LOG,Path,OURS,INCREMENTAL,ARMS,BASELINES,SIZES,read,write)

FORMAL=ROOT/'formal'
CCIM='emot_net_ccim_ft'
TOWERS=[0,1,2]
BENCH='calibration'
DURATIONS=read(Path(__file__).with_name('minutes.json'))
CPU=[f'{p}/ours/{a}' for p in OURS for a in ['teacher','fusion']]
JOBS=list(DURATIONS)+CPU
STATE=LOG/'dispatch.json'
PACK=LOG/'packing.json'


def validate():
    expected={f'{p}/{m}' for p in INCREMENTAL for m in BASELINES if (m,p)!=('multi_lane','b5c3')}
    expected.update(f'{p}/ours/{a}' for p in OURS for a in ARMS)
    assert len(expected)==95 and set(DURATIONS)==expected
    assert sum(len(SIZES[p]) for p in INCREMENTAL)*17+1==375
    assert len(BASELINES)==16 and len(CPU)==8
    assert all(t>0 for t in DURATIONS.values())


def marker(key):
    if key==BENCH:
        return PACK
    p,m,*arm=key.split('/')
    return FORMAL/p/m/(arm[0]+'.json' if arm else 'metrics.json')


def command(key):
    if key==BENCH:
        return ['packing']
    p,m,*arm=key.split('/')
    if m=='ours':
        return ['ours',p,'formal',*arm]
    return ['baseline',m,p,'formal']


def table():
    rows=[]
    for p in SIZES:
        methods=['ours'] if p=='joint26' else list(BASELINES)+['ours']
        for m in methods:
            file=FORMAL/p/m/'metrics.json'
            if not file.exists():
                continue
            record=read(file)
            for split in ['cumulative','all_val']:
                info=record[split]
                assert len(info['stages'])==len(SIZES[p])
                r=info['summary']
                rows.append((p,m,split,len(info['stages']),r['samples'],r['mAP'],r['cF1'],r['oF1'],
                             r['average_mAP'] if p!='joint26' else '',record.get('source',str(file))))
    tmp=ROOT/'results.partial'
    with tmp.open('w') as f:
        w=csv.writer(f)
        w.writerow(['protocol','method','population','stages','persons','Last_mAP','cF1','oF1','Avg_mAP','source'])
        w.writerows(rows)
    tmp.replace(ROOT/'results.csv')
    return len(rows)//2


def initial():
    state={}
    def adopt(key,tag,gpus):
        if alive(tag):
            state[key]=dict(tag=tag,gpus=gpus,tries=1,started=(LOG/f'{tag}.log').stat().st_ctime)
    for i,p in enumerate(INCREMENTAL):
        adopt(f'{p}/benet_ft','benet_'+p,[4+i])
    adopt('b5c3/'+CCIM,'ccim_b5c3',TOWERS)
    adopt('joint26/ours/full','jointfull',[3])
    for p in OURS:
        adopt(f'{p}/ours/teacher','teach_'+p,[])
    return state


def alive(tag):
    return subprocess.run(['tmux','has-session','-t','=bold_all_'+tag],stderr=subprocess.DEVNULL).returncode==0


def launch(state,key,gpus):
    count=state.get(key,{}).get('tries',0)+1
    tag=key.replace('/','_')+'_'+str(count)
    env=','.join(map(str,gpus)) or '-1'
    script=shlex.join(['bash','scripts/bold/run_all.sh',*command(key)])
    cmd=f'export CUDA_VISIBLE_DEVICES={env}; exec {script} >>{LOG}/{tag}.log 2>&1'
    print(time.ctime(),'launch',key,gpus,tag,flush=True)
    state[key]=dict(tag=tag,gpus=gpus,tries=count,started=time.time())
    write(STATE,state)
    subprocess.run(['tmux','new-session','-d','-s','bold_all_'+tag,cmd],check=True)


def resource_sample():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu,power.draw',
                                 '--format=csv,noheader,nounits'],text=True)
    free={}
    mem=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))//1024
    shm=shutil.disk_usage('/dev/shm')
    disk=shutil.disk_usage(ROOT).free//2**30
    with (LOG/'gpu.csv').open('a') as f:
        for line in text.splitlines():
            i,v,*other=line.split(',')
            free[int(i)]=int(v)
            print(time.strftime('%F %T'),line,mem,shm.free//2**20,disk,sep=',',file=f)
    assert set(free)==set(range(8))
    return free,(mem>=32768 and shm.free>shm.total//4 and disk>=80)


def ready(key,done):
    if key.endswith('/fusion'):
        return all(key[:-6]+a in done for a in ARMS+['teacher'])
    return True


def cycle(state):
    free,healthy=resource_sample()
    done={k for k in JOBS if marker(k).is_file()}
    running={}
    for k,v in state.items():
        if v.get('stopped'):
            continue
        if alive(v['tag']):
            running[k]=v
        else:
            v['stopped']=time.time()
            print(time.ctime(),'completed' if marker(k).exists() else 'failed',k,v['tag'],flush=True)
            if k==BENCH and not PACK.exists():
                write(PACK,dict(enabled=False,reason='probe_failed'))
    write(STATE,state)
    failed={k for k,v in state.items() if k not in done and k not in running and k!=BENCH and v['tries']>=3}
    pending=[k for k in JOBS if k not in done|failed and k not in running and ready(k,done)]
    def retry(k):
        return time.time()-state.get(k,{}).get('stopped',0)>30
    busy=[i for v in running.values() for i in v['gpus']]
    idle=[i for i in range(8) if i not in busy and free[i]>22500]
    def start(k,ids):
        launch(state,k,ids)
        running[k]=state[k]
        if k in pending:
            pending.remove(k)
        for i in ids:
            if i in idle:
                idle.remove(i)
    if healthy:
        for k in pending[:]:
            if k in CPU and retry(k):
                start(k,[])
        towers=[k for k in pending if k.endswith('/'+CCIM)]
        primary=next((k for k in running if k.endswith('/'+CCIM)),None)
        side_ok=PACK.exists() and read(PACK).get('enabled') and all(
            k.split('/')[-1] in ('multi_lane','finetune','emot_net_ft') for k,v in running.items()
            if set(v['gpus']).intersection(TOWERS)) and all(free[g]>6250 for g in TOWERS)
        if towers and not primary and (set(TOWERS)<=set(idle) or side_ok):
            if not PACK.exists() and 'b5c3/'+CCIM in done and len(towers)>=2:
                start(BENCH,TOWERS)
            elif retry(towers[0]):
                primary=towers[0]
                start(primary,TOWERS)
        if primary and PACK.exists() and read(PACK).get('enabled') and not failed:
            for gpu,m,reserve in [(0,'multi_lane',3500),(1,'emot_net_ft',3500),(2,'finetune',6500)]:
                choices=[k for k in pending if k.endswith('/'+m) and k not in state]
                if choices and busy.count(gpu)<=1 and free[gpu]>reserve+2750 and time.time()-state[primary]['started']>60*(gpu+1):
                    start(max(choices,key=DURATIONS.get),[gpu])
        for gpu in idle[:]:
            if gpu in TOWERS and towers:
                continue
            eligible=[k for k in pending if k in DURATIONS and not k.endswith('/'+CCIM) and retry(k)]
            if not eligible:
                break
            def priority(k):
                return (k.startswith('joint26/') and gpu==3,k.endswith('/full'),DURATIONS[k])
            start(max(eligible,key=priority),[gpu])
    total=table()
    status=dict(updated=time.strftime('%F %T'),resources_ok=healthy,results=total,expected_results=69,
                gpu_done=len(done.intersection(DURATIONS)),gpu_total=95,done=sorted(done),
                running=running,failed=sorted(failed),queued=sorted(set(JOBS)-done-set(running)-failed))
    write(LOG/'status.json',status)
    if len(done)==len(JOBS) and total==69:
        print(time.ctime(),'all 69 combinations verified',flush=True)
        return True
    if failed and not running and not pending:
        print('blocked jobs',status['queued'],'failures',status['failed'],flush=True)
        raise SystemExit(2)
    return False


def main():
    validate()
    lock=(LOG/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for m in BASELINES:
        assert (ROOT/'smoke/b5c3'/m/'metrics.json').exists(),m
    for p in ['b10c4','joint26']:
        assert (ROOT/'smoke'/p/'ours/metrics.json').exists(),p
    state=read(STATE) if STATE.exists() else initial()
    write(STATE,state)
    while True:
        try:
            if cycle(state):
                return
        except Exception:
            import traceback
            traceback.print_exc()
        time.sleep(15)


if __name__=='__main__':
    main()
