import unittest
from scripts.bold.all import queue as q
from scripts.bold.all.packing import accept,GPU,MAIN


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
        solo={m:[5.,6.] for m in GPU}
        shared={m:[6.,7.] for m in GPU}
        self.assertTrue(accept(solo,shared))
        shared[MAIN][1]=8.
        self.assertFalse(accept(solo,shared))
        shared[MAIN][1]=7.
        shared['multi_lane'][0]=20.
        self.assertFalse(accept(solo,shared))
