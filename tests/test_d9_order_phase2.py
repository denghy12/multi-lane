import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.emotic import d9_order_idle as idle
from scripts.emotic import d9_order_phase2 as phase


class IdleTests(unittest.TestCase):
    def setUp(self):
        self.gpu = '\n'.join(f'{i}, GPU-{i}, 41, 0' for i in range(8))
        self.ok = idle.inspect(self.gpu, '')
        self.timer = idle.Window()

    def test_exact_window(self):
        for second in range(900):
            self.assertEqual(self.timer.update(self.ok, second), second)
        self.assertLess(self.timer.update(self.ok, 899.99), idle.IDLE_SECONDS)
        self.assertEqual(self.timer.update(self.ok, 900), idle.IDLE_SECONDS)

    def test_single_busy_device_at_second_899(self):
        for second in range(899):
            self.timer.update(self.ok, second)
        other = idle.inspect(self.gpu, 'GPU-6, 789')
        self.assertEqual(other['busy'], [6])
        self.assertEqual(self.timer.update(other, 899), 0)
        self.assertEqual(self.timer.update(self.ok, 900), 0)
        for second in range(901, 1800):
            self.assertLess(self.timer.update(self.ok, second), idle.IDLE_SECONDS)
        self.assertEqual(self.timer.update(self.ok, 1800), 900)

    def test_missing_invalid_duplicate_or_active_devices(self):
        for text in (self.gpu[16:], self.gpu + '\n0,GPU-0,41,0', self.gpu.replace('41', 'N/A')):
            with self.assertRaises(ValueError):
                idle.inspect(text, '')
        for val in ('256, 0', '41, 1'):
            self.assertEqual(idle.inspect(self.gpu.replace('41, 0', val, 1), '')['busy'], [0])

    def test_reset_on_gap_error_or_replacement(self):
        for sec in range(6):
            self.timer.update(self.ok, sec)
        self.assertEqual(self.timer.update(self.ok, 11), 0)
        self.assertEqual(self.timer.update(self.ok, 12), 1)
        with patch.object(idle.subprocess, 'check_output', side_effect=OSError('query failed')):
            self.assertEqual(self.timer.update(idle.sample(), 13), 0)
        self.assertEqual(self.timer.update(self.ok, 14), 0)
        new = idle.inspect(self.gpu.replace('GPU-7', 'GPU-8'), '')
        self.assertEqual(self.timer.update(new, 15), 0)

    def test_busy_at_last_recheck_blocks_dispatch(self):
        with TemporaryDirectory() as d:
            tmp = Path(d)
            ticket = tmp / 'ticket.json'
            ticket.write_text(json.dumps({'revision': 'abc'}))
            busy = idle.inspect(self.gpu, 'GPU-2, 712')
            with patch.object(idle, 'LOG', tmp), patch.object(idle, 'ARM', ticket), \
                    patch.object(idle, 'sample', side_effect=[self.ok, self.ok, busy, self.ok]), \
                    patch.object(idle, 'IDLE_SECONDS', 1), patch.object(idle.time, 'sleep'), \
                    patch.object(idle.time, 'monotonic', side_effect=[0,0,0,1,1,1,2,2,2]), \
                    patch.object(idle.subprocess, 'check_output', return_value='abc'), \
                    patch.object(idle.subprocess, 'call') as dispatch, patch('builtins.print'):
                with self.assertRaises(StopIteration):
                    idle.wait()
                dispatch.assert_not_called()
                self.assertFalse((tmp / 'dispatch.json').exists())
                self.assertEqual(phase.read(tmp / 'idle.json')['seconds'], 0)


class GroupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        for key, value in [('BASE', root), ('STATUS', root / 'status.json')]:
            m = patch.object(phase, key, value)
            m.start()
            self.addCleanup(m.stop)
        self.job = dict(order='R1', protocol='b10c4', visual_updates=240, stages=5)
        self.src = root / 'R1/b10c4/formal'
        self.ref = root / 'R1/reference/b10c4'
        for p in (self.src, self.ref):
            p.mkdir(parents=True)
        for kind in ('folds', 'audit'):
            path = self.src / (kind + '.json')
            path.write_text('{}')
            self.job[kind + '_sha256'] = phase.sha(path)
        self.queue = phase.Queue(dict(jobs=[self.job], revision='fake'), dict(uuids=[]))
        self.calls = []

    def fake(self, label, command, gpu=None, retry_oom=False):
        self.calls.append((label, gpu))
        if label in phase.ARMS:
            arm = self.src / 'branches' / label
            (arm / 'history').mkdir(parents=True)
            idle.write(arm / 'config.json', dict(folds_sha256=self.job['folds_sha256'], seed=1, epochs=30,
                       batch_size=64, smoke=False, arm=label))
            for t in range(5):
                idle.write(arm / 'history' / f'task{t}.json',
                           dict(epochs=[dict(skipped=0, updates=0 if t else 1, mean_batch_losses={'bce':.5})]*30))
        if label in ('visual_val', 'reference_val'):
            root = self.src if label == 'visual_val' else self.ref
            val = root / 'val_metrics.json'
            val.write_text('{}')
            idle.write(root / 'validation_seal.json', {str(val): phase.sha(val)})
        if label.endswith('_test'):
            phase.check_seal(self.src)
            phase.check_seal(self.ref)

    def test_all_eight_arms_and_both_seals_before_test(self):
        with patch.object(self.queue, 'worker', self.fake), patch.object(phase, 'summarize', return_value=True):
            self.assertTrue(self.queue.one(self.job))
        self.assertEqual(sorted((dev, label) for label, dev in self.calls if label in phase.ARMS),
                         list(enumerate(phase.ARMS)))
        labels = [x[0] for x in self.calls]
        self.assertEqual(labels[-4:], ['reference_val','io_test','visual_test','reference_test'])
        self.assertEqual(sum(x.startswith('reference_') and x[-1].isdigit() for x in labels), 5)
        self.assertLess(labels.index('visual_val'), labels.index('prepare'))

    def test_invalid_validation_lock_prevents_test(self):
        def mutate(*args):
            self.fake(*args)
            if args[0] == 'reference_val':
                (self.ref / 'val_metrics.json').write_text('tampered')
        with patch.object(self.queue, 'worker', mutate), self.assertRaisesRegex(ValueError, 'Sealed input changed'):
            self.queue.one(self.job)
        self.assertNotIn('io_test', [x[0] for x in self.calls])
