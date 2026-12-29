from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from scripts.emotic import d9_order_flexible as f


class FlexibleDispatch(unittest.TestCase):
    def setUp(self):
        self.free = {i: 24050 for i in f.ORDER}
        self.count = dict.fromkeys(f.ORDER, 0)

    def pick(self, own=None, hold=(), shm=2500, exclusive=False):
        return f.choose(self.free, self.count, own or {}, set(hold), shm, exclusive)

    def test_ties_and_external(self):
        self.assertEqual(self.pick(), 4)
        self.assertEqual(self.pick(hold=(4, 5, 6)), 7)
        self.count[4] = 1
        self.free[4] = 17000
        self.assertEqual(self.pick(), 5)
        self.assertIsNone(self.pick(hold=range(1, 4), shm=1200))

    def test_release_and_unknown_clients(self):
        for i in f.ORDER:
            self.free[i], self.count[i] = 17000, 1
        self.assertIsNone(self.pick())
        self.assertEqual(self.pick({6:1}), 6)
        self.assertIsNone(self.pick({6:1}, exclusive=True))
        self.free[2], self.count[2] = 24055, 0
        self.assertEqual(self.pick({6:1}), 2)

    def test_full(self):
        for i in f.ORDER:
            self.free[i], self.count[i] = 3600, 3
        self.assertIsNone(self.pick(self.count))

    def test_test_capture_moves_off_gpu_zero(self):
        with tempfile.TemporaryDirectory() as d, patch.object(f.q, 'LOG', Path(d)), \
             patch.object(f.subprocess, 'Popen') as run:
            pool = f.Pool({'jobs':[]}, list(range(8)), {})
            pool.publish = Mock()
            pool.reserve = Mock(return_value=7)
            pool.in_use = {7}
            worker = f.Flexible(pool)
            worker.group = 'b6c5_R2'
            run.return_value.wait.return_value = 0
            worker.worker('io_test', ['echo', 'fake'], 0)
            self.assertEqual(run.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '7')
            self.assertFalse(pool.in_use)
            self.assertFalse(pool.active)

    def test_completed_branch_does_not_start(self):
        with tempfile.TemporaryDirectory() as d, patch.object(f.p, 'OUT', Path(d)):
            pool = f.Pool({'jobs':[]}, list(range(8)), {})
            pool.publish = Mock()
            pool.reserve = Mock(side_effect=AssertionError)
            worker = f.Flexible(pool)
            worker.group = 'b6c5_R2'
            path = f.p.branch(worker.group, 'full')
            path.mkdir(parents=True)
            (path/'training_complete.json').touch()
            worker.worker('full', ['noop'], 0, True)
            self.assertFalse(pool.active)
