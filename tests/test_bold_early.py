import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts.bold.all import early


class EarlyFeatures(unittest.TestCase):
    def test_only_stable_checkpoints_with_two_tasks_left(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(early,'ROOT',Path(folder)):
            root=Path(folder)/'visual/b6c5/formal'
            ck=root/'branches/full/compact_checkpoints'
            ck.mkdir(parents=True)
            path=ck/'task0.pth'
            path.touch()
            self.assertEqual(early.eligible('b6c5','full'),[])
            old=time.time()-60
            os.utime(path,(old,old))
            self.assertEqual(early.eligible('b6c5','full'),[0])
            for split in ['train','val']:
                self.assertEqual(early.eligible('b6c5','full'),[0])
                capture=root/'capture/full'/split
                capture.mkdir(parents=True)
                (capture/'task0.json').touch()
            self.assertEqual(early.eligible('b6c5','full'),[])
            path=ck/'task1.pth'
            path.touch()
            os.utime(path,(old,old))
            self.assertEqual(early.eligible('b6c5','full'),[1])
            (ck/'task3.pth').touch()
            self.assertEqual(early.eligible('b6c5','full'),[])
