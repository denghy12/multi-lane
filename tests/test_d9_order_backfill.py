import unittest
from scripts.emotic import d9_order_backfill as b


class Backfill(unittest.TestCase):
    def setUp(self):
        self.status = dict(current=b.PRIMARY, status='RUNNING', pending=list(b.NEXT),
                           active={'fold4': {'gpu': 5}})
        self.free = dict.fromkeys(range(8), 24065)
        self.clients = dict.fromkeys(range(8), 0)
        self.todo = {(g, i) for g in b.NEXT for i in range(8)}

    def plan(self, idle=(5,), owned=None, shm=3000):
        return b.choose(self.status, self.free, self.clients, owned or {}, self.todo, shm, set(idle))

    def test_protect_test_and_active(self):
        self.assertIsNone(self.plan((0, 5)))
        self.status['active'] = {'io_fold4': {'gpu': 5}}
        self.assertIsNone(self.plan())
        self.status['active'] = {'prepare': {'gpu': None}}
        self.assertEqual(self.plan(), (b.NEXT[0], 5, 5))

    def test_no_foreign_or_transient_or_shared_memory_pressure(self):
        self.assertIsNone(self.plan(()))
        self.assertIsNone(self.plan((1,), shm=900))
        self.clients[1] = 1
        self.free[1] = 17100
        self.assertIsNone(self.plan((1,)))

    def test_fill_only_our_own_slot(self):
        self.clients[6] = 1
        self.free[6] = 17100
        key = (b.NEXT[0], 6)
        self.todo.remove(key)
        self.assertEqual(self.plan((), {6: [key]}), (b.NEXT[1], 6, 6))
        self.clients[6] = 2
        self.assertIsNone(self.plan((), {6: [key]}))

    def test_handoff_and_failure(self):
        self.status['current'] = b.NEXT[0]
        self.assertIsNone(self.plan((1,)))
        self.status.update(current=b.PRIMARY, status='FAILED')
        self.assertIsNone(self.plan((1,)))

    def test_remap_unstarted_arm(self):
        self.todo = {(g, 2) for g in b.NEXT}
        self.clients[2] = 1
        self.assertEqual(self.plan((7,)), (b.NEXT[0], 2, 7))
        self.todo.remove((b.NEXT[0], 2))
        self.free[7] = 10300
        self.clients[7] = 1
        self.assertEqual(self.plan((), {7: [(b.NEXT[0], 2)]}), (b.NEXT[1], 2, 7))
