from pathlib import Path
import fcntl
import tempfile
import unittest
from unittest.mock import patch

from scripts.emotic import d9_order_parallel as parallel


class Admission(unittest.TestCase):
    def test_use_two_or_three_clients(self):
        self.assertTrue(parallel.can_start(1, 17255, 1, 2250))
        self.assertTrue(parallel.can_start(2, 10448, 2, 2250))
        self.assertFalse(parallel.can_start(3, 3617, 3, 2900))

    def test_defer(self):
        for resources in [(1, 23200, 1, 3400), (2, 15200, 2, 3000), (2, 10314, 3, 3000),
                          (2, 10001, 2, 1160), (2, 8850, 2, 3500), (1, 16300, 0, 2500)]:
            self.assertFalse(parallel.can_start(*resources))

    def test_native_lock_read_without_altering(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(parallel, 'OUT', Path(directory)):
            loc = parallel.branch('b5c3_R1', 'full')
            self.assertFalse(parallel.running('b5c3_R1', 'full'))
            loc.mkdir(parents=True)
            with (loc / 'stage1.lock').open('a') as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                self.assertTrue(parallel.running('b5c3_R1', 'full'))
                self.assertFalse(parallel.running('b5c3_R2', 'full'))
            self.assertFalse(parallel.running('b5c3_R1', 'full'))
            self.assertFalse(parallel.branch('b5c3_R2', 'full').exists())
