# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise a shared picker GPU queue on a CPU, with no CryoSPARC connection."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import batch_runner
import gpu_scheduler as gpu
from teach_session import _YoloTask


class QueueTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.queue = self.root/'queue'
        env = patch.dict(os.environ, LIVE_PICKER_GPU_QUEUE=str(self.queue))
        env.start()
        self.addCleanup(env.stop)

    def wait_for(self, active=None, interactive=0, production=0):
        expected = dict(active=active, waiting=dict(interactive=interactive, production=production))
        deadline = time.monotonic()+5
        while time.monotonic()<deadline:
            if gpu.status()==expected:
                return
            time.sleep(.01)
        self.assertEqual(gpu.status(), expected)

    def worker(self, kind):
        # A separate interpreter mimics a server worker, including abrupt exit.
        code = """import gpu_scheduler, sys
with gpu_scheduler.slot(sys.argv[1]):
    sys.stdin.readline()
"""
        child = subprocess.Popen([sys.executable, '-B', '-c', code, kind],
                                 cwd=Path(gpu.__file__).parent, stdin=subprocess.PIPE)
        self.addCleanup(child.communicate, timeout=5)
        return child

    def test_personal_mode_and_directory_permissions(self):
        with patch.dict(os.environ, LIVE_PICKER_GPU_QUEUE=''):
            with gpu.slot() as granted:
                self.assertTrue(granted)
                self.assertIsNone(gpu.status())
            self.assertFalse(self.queue.exists())
        self.queue.mkdir()
        self.queue.chmod(0o755)
        with self.assertRaises(ValueError):
            gpu.status()

    def test_exceptions_nested_calls_and_pause(self):
        with self.assertRaisesRegex(RuntimeError, 'fit failed'):
            with gpu.slot():
                with gpu.slot():
                    self.wait_for('interactive')
                    with patch.dict(os.environ, LIVE_PICKER_GPU_QUEUE=''):
                        self.assertEqual(gpu.status(directory=self.queue)['active'], 'interactive')
                raise RuntimeError('fit failed')
        paused = Event()
        paused.set()
        with gpu.slot('production', cancel=paused) as granted:
            self.assertFalse(granted)
        self.wait_for()

    def test_interactive_priority_and_worker_crashes(self):
        with gpu.slot('production'):
            batch = self.worker('production')
            self.wait_for('production', production=1)
            preview = self.worker('interactive')
            self.wait_for('production', interactive=1, production=1)
        self.wait_for('interactive', production=1)
        preview.kill()
        preview.wait(timeout=5)
        self.wait_for('production')
        abandoned = self.worker('interactive')
        self.wait_for('production', interactive=1)
        abandoned.kill()
        abandoned.wait(timeout=5)
        self.wait_for('production')
        batch.communicate(timeout=5)
        self.assertEqual(batch.returncode, 0)
        self.wait_for()

    def test_old_batch_takes_precedence(self):
        history = []

        def request(kind):
            with gpu.slot(kind):
                history.append(kind)

        # Simulate the age advantage without a five-second sleep.
        times = iter([0, 1, gpu._PRIORITY_NS+2])
        clock = SimpleNamespace(monotonic_ns=lambda: next(times), sleep=time.sleep)
        with patch.object(gpu, 'time', clock), ThreadPoolExecutor(max_workers=2) as pool:
            with gpu.slot():
                pool.submit(request, 'production')
                self.wait_for('interactive', production=1)
                pool.submit(request, 'interactive')
                self.wait_for('interactive', interactive=1, production=1)
        self.assertEqual(history, ['production','interactive'])

    def test_fit_can_run_between_two_planes_in_one_batch(self):
        history = []
        items = [dict(uid=str(i+1), shape=[89,115], native_shape=[269,346], psize_A=3.)
                 for i in range(2)]

        def score(*args, **kwargs):
            history.append(gpu.status()['active'])

        def predict(*args):
            history.append(gpu.status()['active'])
            if len(history)==1:
                task = _YoloTask(worker, (None,None,0,20,None), 1, 0, {}, [], [], {})
                pool.submit(task.run)
                self.wait_for('production', interactive=1)
            return []

        worker = SimpleNamespace(score=score)
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.assertTrue(batch_runner.run(
                self.root, dict(images=items, bin=3),
                lambda _: np.ones((89,115), np.float32), net=None,
                diameter=110, threshold=.70, paused=Event(), progress=lambda *args: None,
                batch_size=2, predict_plane=predict))
        self.assertEqual(history, ['production','interactive','production'])
        self.wait_for()
