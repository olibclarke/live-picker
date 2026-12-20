# SPDX-License-Identifier: AGPL-3.0-only
"""Local Mac production only. A private helper owns Core ML and its compiled models.

A reviewed preview supplies immutable weights. Preparation never takes the
session lock or blocks a label edit. A production run holds the helper until
all of its inference threads have finished, including during pause and failure.
"""
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
import json
import mmap
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
from threading import Lock, Timer, current_thread

import numpy as np
import torch


_BATCH = 8
_INPUT = (_BATCH, 3, 320, 320)
_OUTPUT = (_BATCH, 5, 2100)
_SIZE = (int(np.prod(_INPUT)) + int(np.prod(_OUTPUT))) * 4
METAL = 'Apple GPU · Metal (MPS)'
CORE = 'Apple Neural Engine · Core ML (FP16)'


def local_engine(root, device, connected):
    if (str(device) != 'mps' or connected or sys.platform != 'darwin'
            or platform.machine() != 'arm64' or os.environ.get('LIVE_PICKER_SERVER_WORKER') == '1'
            or os.environ.get('LIVE_PICKER_NEURAL_ENGINE') == '0'):
        return None
    issue = ''
    try:
        if int(platform.mac_ver()[0].split('.')[0] or 0) < 14:
            issue = 'Neural Engine inference needs macOS 14 or later.'
        elif version('coremltools') != '9.0' or np.lib.NumpyVersion(np.__version__) >= '2.4.0':
            issue = 'Core ML requires coremltools 9.0 and NumPy below 2.4.'
    except PackageNotFoundError:
        issue = 'Core ML is not installed in this environment.'
    return Engine(Path(root)/'.neural-engine', issue)


def _arrays(buf):
    tiles = np.ndarray(_INPUT, dtype=np.float32, buffer=buf)
    return tiles, np.ndarray(_OUTPUT, dtype=np.float32, buffer=buf, offset=tiles.nbytes)


def _serve():
    from metal_worker import Worker
    os.umask(0o077)
    torch.set_num_threads(2)
    root, channel, fd = sys.argv[1:]
    worker = Worker(Path(root))
    with (socket.socket(fileno=int(channel)) as sock, sock.makefile('rb') as stream,
          mmap.mmap(int(fd), _SIZE) as buf):
        tiles, result = _arrays(buf)
        for line in stream:
            action, mid, path = json.loads(line)
            if action == 'prepare':
                ready = worker.prepare(mid, Path(path) if path else None)
            elif action == 'predict':
                result[:] = worker.predict(mid, tiles)
                ready = True
            else:
                raise ValueError('Unexpected Core ML request.')
            sock.sendall(b'1' if ready else b'0')


class _Client:
    """The child inherits a socket pair and an anonymous buffer, never an open port."""

    def __init__(self, root):
        self.root = root
        self.model_id = None
        self.sock, peer = socket.socketpair()
        try:
            with peer, tempfile.TemporaryFile() as shared:
                shared.truncate(_SIZE)
                self.buf = mmap.mmap(shared.fileno(), _SIZE)
                self.tiles, self.result = _arrays(self.buf)
                # The portable launcher may have unpacked the source into a private directory.
                bootstrap = ('import sys; sys.path.insert(0, sys.argv.pop(1)); '
                             'from neural_engine import _serve; _serve()')
                fds = (peer.fileno(), shared.fileno())
                self.child = subprocess.Popen(
                    [sys.executable, '-I', '-B', '-c', bootstrap, str(Path(__file__).resolve().parent),
                     str(root), *map(str, fds)], pass_fds=fds, stdin=subprocess.DEVNULL,
                    env=dict(os.environ, TQDM_DISABLE='1', YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false'))
        except Exception:
            self.sock.close()
            raise

    def _request(self, action, mid, path=None):
        self.sock.settimeout(120 if action=='prepare' else 30)
        self.sock.sendall((json.dumps([action, mid, path])+'\n').encode())
        response = self.sock.recv(1)
        if response not in (b'0',b'1'):
            raise RuntimeError('Core ML helper disconnected.')
        return response == b'1'

    def prepare(self, mid, net):
        # A disk hit also avoids a Metal to CPU copy of the checkpoint.
        if not self._request('prepare', mid):
            from yolo_production import _arrays
            with tempfile.NamedTemporaryFile(dir=self.root) as snapshot:
                np.savez(snapshot, **_arrays(net))
                snapshot.flush()
                if not self._request('prepare', mid, snapshot.name):
                    raise RuntimeError('Core ML model preparation failed.')
        self.model_id = mid

    def predict(self, mid, tiles):
        # The detection head emits all anchors. Keep thresholding and suppression
        # in the exact same picker code as PyTorch, even for a partial last batch.
        out = np.empty((len(tiles), *_OUTPUT[1:]), np.float32)
        for start in range(0, len(tiles), _BATCH):
            chunk = tiles[start:start+_BATCH]
            n = len(chunk)
            self.tiles[:n] = chunk.detach().cpu().contiguous().numpy()
            if n < _BATCH:
                self.tiles[n:] = 0
            if not self._request('predict', mid):
                raise RuntimeError('Core ML prediction failed.')
            out[start:start+n] = self.result[:n]
        return torch.from_numpy(out)

    def close(self):
        self.sock.close()
        try:
            self.child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        self.buf.close()


class Engine:
    def __init__(self, root, issue='', delay=.8):
        self.root, self.issue, self.delay = root, issue, delay
        self._lock = Lock()
        self._serial = Lock()
        self._timer = self._client = None
        self._target = self._ready = None
        self._reason = ''
        self._closed = False

    def prime(self):
        """Let the child import Torch and Core ML during the first training update."""
        if self.issue or self._closed or self._client or not self._serial.acquire(blocking=False):
            return
        try:
            if not self._closed and self._client is None:
                self._client = _Client(self.root)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f'Core ML helper did not start. {exc}', file=sys.stderr)
        finally:
            self._serial.release()

    def _reset(self):
        if self._timer:
            self._timer.cancel()
        self._timer = self._target = None
        self._reason = ''

    def invalidate(self):
        with self._lock:
            self._reset()

    def review(self, mid, net):
        with self._lock:
            if self._closed or self.issue:
                return
            if mid == self._target and (self._timer or self._reason or self._live(mid)):
                return
            self._reset()
            self._target = mid
            if hasattr(net, 'rejection_projection'):
                self._reason = 'This detector uses a learned rejection correction.'
            elif not self._live(mid):
                self._timer = Timer(self.delay, self._prepare, (mid, net))
                self._timer.daemon = True
                try:
                    self._timer.start()
                except RuntimeError:
                    self._timer = None
                    self._reason = 'Could not start background preparation.'

    def _live(self, mid):
        client = self._client
        return self._ready == mid and client is not None and client.model_id == mid and client.child.poll() is None

    def status(self, mid):
        with self._lock:
            reason = self.issue or (self._reason if mid == self._target else '')
            if reason:
                return dict(state='unavailable', message=reason+' This run will use Metal.')
            if mid == self._target and self._live(mid):
                return dict(state='ready', message='Ready for this model.')
            if self._target != mid or not self._timer:
                return dict(state='unavailable', message='This run will use Metal.')
            return dict(state='preparing', message='Preparing in the background. Starting now uses Metal.')

    def _drop(self):
        with self._lock:
            client, self._client, self._ready = self._client, None, None
        if client:
            client.close()

    def _load(self, mid, net):
        if self._client and self._client.child.poll() is not None:
            self._drop()
        if self._client is None:
            self._client = _Client(self.root)
        if self._client.model_id != mid:
            self._client.prepare(mid, net)

    def _prepare(self, mid, net):
        with self._serial:
            with self._lock:
                # Undo can restore the same model ID while an old update is in flight.
                if self._timer is not current_thread() or self._closed:
                    return
                self._ready = None
            try:
                self._load(mid, net)
            except Exception as exc:
                self._drop()
                print(f'Core ML preparation failed. {exc}', file=sys.stderr)
                with self._lock:
                    if self._timer is current_thread():
                        self._reason = 'Core ML preparation failed.'
            else:
                with self._lock:
                    self._ready = mid
            finally:
                with self._lock:
                    if self._timer is current_thread():
                        self._timer = None

    @contextmanager
    def production(self, mid, net):
        """Pin the exact frozen revision, restoring it from the snapshot on resume."""
        with self._serial:
            if self._closed or self.issue:
                raise RuntimeError('Core ML is unavailable.')
            try:
                self._load(mid, net)
            except Exception:
                self._drop()
                raise
            with self._lock:
                self._ready = mid
            io_lock = Lock()
            def predict(tiles):
                try:
                    with io_lock:
                        return self._client.predict(mid, tiles)
                except Exception as exc:
                    self._drop()
                    raise RuntimeError('Core ML stopped. Resume this run or start a separate run on Metal.') from exc
            yield predict

    def close(self):
        with self._lock:
            self._closed = True
            self._reset()
            client = self._client
        # All production jobs have stopped. Interrupt any pending compile response.
        if client:
            try:
                client.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        with self._serial:
            self._drop()
