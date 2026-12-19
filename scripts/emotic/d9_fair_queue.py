"""Queue the 14 sequential branches by remaining work. Each worker sees one GPU."""
import os
from pathlib import Path
import subprocess
import sys
import time
import json

ROOT=Path('output/d9_fold_fair/seed1')
LOG=Path('logs/d9_fold_fair/seed1')
CHAINS=[(m,f) for m in ('random','online') for f in range(7)]
STEPS=(84,69,14,156,68,40,10,24)


def cards():
    try:
        data=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                      '--format=csv,noheader,nounits'],text=True,timeout=10)
        return [tuple(map(int,row.split(','))) for row in data.splitlines() if row]
    except (ValueError,OSError,subprocess.SubprocessError):
        return []


def next_task(m,f):
    base=ROOT/m/f'branches/fold{f}/done'
    return next((t for t in range(8) if not (base/f'task{t}.json').is_file()),8)


def log(*args):
    print(time.strftime('%F %T'),*args,flush=True)


def main():
    assert (LOG/'smoke.status').read_text().strip()=='ok' and (ROOT/'audit/pass.json').is_file()
    running, delayed, failures, blocked = {}, {}, {}, set()
    while True:
        now=time.monotonic()
        for key,(p,g,t,started) in list(running.items()):
            result=p.poll()
            if result is None:
                continue
            del running[key]
            log('exit',*key,t,'gpu',g,result)
            if result or next_task(*key)!=t+1:
                failures[key]=failures.get(key,0)+1
                if failures[key]>3:
                    blocked.add(key)
                else:
                    delayed[key]=now+45*failures[key]
            else:
                failures.pop(key,None)
        tasks={key:next_task(*key) for key in CHAINS}
        status=dict(next_task={f'{m}{f}':t for (m,f),t in tasks.items()},
                    running={f'{m}{f}':dict(gpu=g,pid=p.pid,task=t) for (m,f),(p,g,t,_) in running.items()},
                    time=time.time(),blocked=sorted(blocked))
        tmp=ROOT/'queue.tmp'
        tmp.write_text(json.dumps(status,indent=2))
        tmp.replace(ROOT/'queue.json')
        if not running and all(k in blocked or t==8 for k,t in tasks.items()):
            if blocked:
                raise RuntimeError(f'Failed branches {blocked}')
            log('all 105 visual stages completed')
            break
        waiting=[k for k,t in tasks.items() if t<8 and k not in running and k not in blocked
                 and now>=delayed.get(k,0)]
        free=cards() if waiting else []
        issued=set()
        for k in sorted(waiting,key=lambda k:(tasks[k],k[1])):
            options=[]
            for g,mem,util in free:
                active=[v for v in running.values() if v[1]==g]
                if g in issued or len(active)>=2 or mem<9500:
                    continue
                if active and (now-active[0][3]<28 or mem<10500):
                    continue
                if (failures.get(k) or any(failures.get(j) for j,v in running.items() if v[1]==g)) and active:
                    continue
                options.append((len(active),util//20,-mem,-(active[0][2] if active else 0),g))
            if not options:
                continue
            g=min(options)[-1]
            issued.add(g)
            m,f=k
            t=tasks[k]
            args=[sys.executable,'-u','-m','scripts.emotic.d9_fair_train',m,str(f),str(t)]
            with (LOG/f'{m}{f}.log').open('a') as out:
                p=subprocess.Popen(args,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),
                                   stdout=out,stderr=subprocess.STDOUT)
            running[k]=(p,g,t,now)
            log('start',m,f,'task',t,'gpu',g,'pid',p.pid)
        time.sleep(2)


if __name__=='__main__':
    main()
