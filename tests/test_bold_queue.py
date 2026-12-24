import unittest
from scripts.bold.all import queue as q
from scripts.bold.all.packing import choose,MEM


class TestBoLDQueue(unittest.TestCase):
    def test_inventory(self):
        q.validate()
        self.assertEqual(len(q.JOBS),103)
        self.assertEqual(len(set(map(q.marker,q.JOBS))),103)
        for k in ('b5c3/multi_lane','b5c3/ours/full'):
            self.assertNotIn(k,q.JOBS)
        for k in q.JOBS:
            self.assertIn('formal',q.command(k))

    def test_dependencies(self):
        for p in q.OURS:
            key=p+'/ours/fusion'
            needs={p+'/ours/'+a for a in q.ARMS+['teacher']}
            self.assertTrue(q.ready(key,needs))
            for k in needs:
                self.assertFalse(q.ready(key,needs-{k}))

    def test_contention(self):
        self.assertEqual(set(MEM),set(q.BASELINES)|{'ours'})
        active=['b5c3/emot_net_ccim_ft','joint26/ours/fold1']
        candidates=['b5c3/csc','b5c3/derpp','b5c3/cocoer_ft']
        self.assertEqual(choose(active,candidates,9989,14093,q.DURATIONS),'b5c3/csc')
        self.assertIsNone(choose(active,candidates,9989,10300,q.DURATIONS))
        self.assertIsNone(choose(active,candidates,16100,7900,q.DURATIONS))
        self.assertIsNone(choose(active+['b5c3/multi_lane'],candidates,12800,11200,q.DURATIONS))
        self.assertIsNone(choose(['b6c5/benet_ft'],candidates,1200,22800,q.DURATIONS))

    def test_automated_completion(self):
        pending=list(q.DURATIONS)
        active={}
        now=0
        while pending or active:
            towers=[k for k in pending if k.endswith('/'+q.CCIM)]
            if towers and not any(g in active for g in q.TOWERS):
                task=towers[0]
                pending.remove(task)
                for g in q.TOWERS:
                    active[g]=now+q.DURATIONS[task]
            for g in range(8):
                if g in active or (g in q.TOWERS and towers):
                    continue
                jobs=[k for k in pending if not k.endswith('/'+q.CCIM)]
                k=choose([],jobs,50,23990,q.DURATIONS)
                if k:
                    pending.remove(k)
                    active[g]=now+q.DURATIONS[k]
            self.assertTrue(active)
            now=min(active.values())
            active={g:t for g,t in active.items() if t>now}
        self.assertLess(now,600)
