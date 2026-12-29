import fcntl
from pathlib import Path
import tempfile
import unittest

from scripts.emotic.d9_stack_protocol_train import write, yield_due


class Yield(unittest.TestCase):
    def test_default(self):
        self.assertFalse(yield_due(None))

    def test_lock_and_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write(root / 'config.json', dict(tasks=5, epochs=30))
            with (root / 'stage1.lock').open('a') as lock:
                self.assertTrue(yield_due(root))
                fcntl.flock(lock, fcntl.LOCK_EX)
                for task, epoch, expected in [(3, 30, False), (4, 21, False), (4, 22, True)]:
                    write(root / 'progress.json', dict(task=task, epoch=epoch))
                    self.assertEqual(yield_due(root), expected)
                write(root / 'training_complete.json', {})
                self.assertTrue(yield_due(root))
