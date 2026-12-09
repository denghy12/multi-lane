import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.emotic.d9_fold_queue import (
    JOB_MEMORY_MIB, can_admit, progress_epoch, reservation, train_queue,
)


class FoldQueueTest(unittest.TestCase):
    def test_container_pid_mismatch_does_not_block_warm_job(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'progress.json'
            marker.write_text(json.dumps(dict(epoch=18)))
            job = dict(memory_mib=JOB_MEMORY_MIB, progress=marker)
            # Real GPU0 snapshot: 9735 MiB free, existing fold uses 6096 MiB.
            # No host/container PID correspondence is needed.
            self.assertTrue(can_admit(9735, reservation(job, 17), job))
            self.assertFalse(can_admit(3639, reservation(job, 17), job))

    def test_old_recovery_progress_does_not_release_startup_reservation(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'progress.json'
            marker.write_text(json.dumps(dict(epoch=17)))
            job = dict(memory_mib=JOB_MEMORY_MIB, progress=marker)
            self.assertFalse(can_admit(9735, reservation(job, 17), job))
            marker.write_text('{')
            self.assertFalse(can_admit(9735, reservation(job, 17), job))

    def test_missing_progress_is_cold(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'absent.json'
            job = dict(memory_mib=JOB_MEMORY_MIB, progress=marker)
            self.assertEqual(progress_epoch(marker), 0)
            self.assertFalse(can_admit(9735, reservation(job, 0), job))

    def test_queue_preserves_log_and_collects_subprocess_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'good.log').write_text('previous run\n')
            jobs = [dict(name=name, memory_mib=JOB_MEMORY_MIB,
                         progress=root / (name + '.json'),
                         command=[sys.executable, '-c', code])
                    for name, code in [('good', "print('resumed')"), ('bad', 'raise SystemExit(7)')]]
            with patch('scripts.emotic.d9_fold_queue.subprocess.check_output', return_value='24000'), \
                 patch('scripts.emotic.d9_fold_queue.time.sleep'):
                with self.assertRaisesRegex(RuntimeError, 'train failed'):
                    train_queue(jobs, root, root, concurrency=2)
            state = json.loads((root / 'queue_train.json').read_text())
            self.assertEqual(state['running'], [])
            self.assertEqual({row['name']: row['exit_code'] for row in state['finished']},
                             {'good': 0, 'bad': 7})
            self.assertEqual((root / 'good.log').read_text(), 'previous run\nresumed\n')

    def test_missing_gpu_measurement_never_starts_job(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = dict(name='fold', memory_mib=JOB_MEMORY_MIB,
                       progress=root / 'progress.json', command=['never-start'])
            with patch('scripts.emotic.d9_fold_queue.subprocess.check_output',
                       side_effect=subprocess.CalledProcessError(1, 'nvidia-smi')), \
                 patch('scripts.emotic.d9_fold_queue.subprocess.Popen') as start:
                with self.assertRaises(subprocess.CalledProcessError):
                    train_queue([job], root, root)
                start.assert_not_called()


if __name__ == '__main__':
    unittest.main()
