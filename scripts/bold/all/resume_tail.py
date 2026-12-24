"""Finish the interrupted B8-C6 fold and its CPU fusion with original settings."""
import fcntl
import subprocess
import sys
import time

from . import queue as q

KEY='b8c6/ours/fold3'
FUSION='b8c6/ours/fusion'
REPORT=q.LOG/'tail.json'


def idle_devices():
    free,used,healthy=q.resource_sample()
    if not healthy:
        return set()
    return {i for i in free if free[i]>=22000 and used[i]<700}


def run():
    lock=(q.LOG/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    q.validate()
    state=q.read(q.STATE)
    assert all(q.marker(k).exists() for k in q.JOBS if k not in (KEY,FUSION))
    assert q.table() in (68,69)
    branch=q.ROOT/'visual/b8c6/formal/branches/fold3'
    assert all((branch/'compact_checkpoints'/f'task{t}.pth').is_file() for t in range(3))
    assert q.read(branch/'config.json')['task_sizes']==[8,6,6,6]
    prior=set()
    used=set()
    while not q.marker(KEY).exists():
        v=state[KEY]
        if q.alive(v['tag']):
            time.sleep(10)
            continue
        if v['tries']>=6:
            q.write(REPORT,dict(status='failed',job=KEY,log=v['tag']))
            raise RuntimeError('Additional recovery attempts exhausted')
        available=idle_devices()
        choices=available & prior
        prior=available
        note=dict(status='waiting_for_idle_gpu',updated=time.strftime('%F %T'),job=KEY,
                  last_completed_stage=3,eligible=sorted(available))
        q.write(REPORT,note)
        if not choices:
            print(time.ctime(),'waiting for idle GPU',sorted(available),flush=True)
            time.sleep(15)
            continue
        gpu=min(choices-used or choices)
        used.add(gpu)
        q.launch(state,KEY,[gpu])
        q.write(REPORT,dict(status='resuming',gpu=gpu,tag=state[KEY]['tag']))
        prior=set()
        while q.alive(state[KEY]['tag']):
            q.cycle(state)
            time.sleep(12)
    q.write(REPORT,dict(status='finishing_fusion'))
    while not q.cycle(state):
        time.sleep(10)
    assert q.table()==69
    q.write(REPORT,dict(status='complete',updated=time.strftime('%F %T')))
    subprocess.run([sys.executable,'-m','scripts.bold.all.result_table','final'],check=True)


if __name__=='__main__':
    run()
