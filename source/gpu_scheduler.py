# SPDX-License-Identifier: AGPL-3.0-only
"""One compute slot per server GPU, shared by local picker workers.

Each live ticket owns an exclusive file lock. The kernel releases it on
worker death, so cleanup never depends on wall time or PID reuse. The gate
protects directory changes only; nobody holds it during model execution.
Use a private directory on a local filesystem, one per physical GPU.
"""
from contextlib import contextmanager, nullcontext
import fcntl
import os
from pathlib import Path
import secrets
import sys
from threading import local
import time


_PRIORITY_NS = 5_000_000_000
_POLL_SECONDS = .01
_thread = local()


def _directory(raw=None):
    if raw is None:
        raw = os.environ.get('LIVE_PICKER_GPU_QUEUE')
    if not raw:
        return None
    root = Path(raw)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    stat = root.stat()
    if root.is_symlink() or not root.is_dir() or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise ValueError('Use a private, user-owned GPU queue directory')
    return root


@contextmanager
def _gate(root):
    with (root/'.gate').open('ab') as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        yield


def _live(root):
    """Read the queue while under the gate, cleaning abandoned tickets."""
    active = None
    waiting = []
    for path in root.glob('*.ticket'):
        # Exclusive locks require write access on Linux NFS clients.
        with path.open('r+b') as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                path.unlink()
                continue
        state, kind, stamp, _ = path.stem.split('-')
        if state == 'running':
            active = kind
        else:
            # FIFO within a class. New interactive requests can jump ahead of
            # a batch only for a bounded time, preventing batch starvation.
            rank = int(stamp) - (_PRIORITY_NS if kind == 'interactive' else 0)
            waiting.append((rank, path, kind))
    return active, waiting


def status(*, directory=None):
    """Anonymous counts for a worker, or for the gateway's configured directory."""
    root = _directory(directory)
    if root is None:
        return None
    with _gate(root):
        active, waiting = _live(root)
    counts = dict(interactive=0, production=0)
    for _, _, kind in waiting:
        counts[kind] += 1
    return dict(active=active, waiting=counts)


@contextmanager
def slot(kind='interactive', *, cancel=None, trim=False, device=None):
    """Grant a compute slot. Yield False if a queued production run was paused."""
    if kind not in ('interactive', 'production'):
        raise ValueError('Invalid GPU queue class')
    root = _directory()
    # All workers of this gateway inherit the same CUDA visibility and order.
    # Keep the default queue for GPU 0. Bind the calling thread too, since
    # autocast and some CUDA extensions query the current device internally.
    binding = nullcontext()
    if device is not None:
        import torch
        cuda_device = torch.device(device)
        if cuda_device.type == 'cuda':
            binding = torch.cuda.device(cuda_device)
            if root is not None and cuda_device.index:
                root = _directory(root/f'cuda-{cuda_device.index}')
    if root is None or getattr(_thread, 'active', False):
        with binding:
            yield True
        return

    with _gate(root):
        tag = f'{kind}-{time.monotonic_ns()}-{secrets.token_hex(8)}.ticket'
        path = root/('waiting-'+tag)
        ticket = path.open('xb')
        fcntl.flock(ticket, fcntl.LOCK_EX)
    try:
        while True:
            if cancel is not None and cancel.is_set():
                yield False
                return
            with _gate(root):
                active, waiting = _live(root)
                if active is None and min(waiting)[1] == path:
                    path = path.rename(root/('running-'+tag))
                    break
            time.sleep(_POLL_SECONDS)
        with binding:
            _thread.active = True
            try:
                yield True
            finally:
                _thread.active = False
                # Finish asynchronous submissions before handing off the GPU.
                # Training scratch memory can otherwise stay cached while idle.
                cuda = getattr(sys.modules.get('torch'), 'cuda', None)
                if cuda is not None and cuda.is_initialized():
                    if device is None:
                        cuda.synchronize()
                    elif cuda_device.type == 'cuda':
                        cuda.synchronize(cuda_device)
                    if trim:
                        cuda.empty_cache()
    finally:
        with ticket, _gate(root):
            path.unlink(missing_ok=True)
