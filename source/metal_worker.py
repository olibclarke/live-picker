# SPDX-License-Identifier: AGPL-3.0-only
"""Private Core ML helper. Compile once per frozen detector and warm at its final URL."""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

import teach_yolo as yolo


_LIMIT = 16
_ENTRY = re.compile(r'ane-[0-9a-f]{64}')
_INPUT = (8, 3, 320, 320)
_OUTPUT = (8, 5, 2100)


def _platform_key(ct):
    chip = platform.machine()
    if platform.system() == 'Darwin':
        try:
            chip = subprocess.check_output(['/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'],
                                           text=True, timeout=5, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            # Restricted processes may only expose the architecture and kernel build.
            pass
    graph = sha256(Path(__file__).with_name('metal_export.py').read_bytes()).hexdigest()
    return json.dumps([graph, _INPUT, _OUTPUT, yolo.RECIPE, yolo.VERSION,
                       torch.__version__, ct.__version__, platform.mac_ver()[0], platform.version(), chip])


def _read_weights(path, layout, model_id):
    """Check the NPY headers against known tensor shapes before allocating any arrays."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError('Invalid detector snapshot.')
    tensors = {}
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(name+'.npy' for name in layout):
            raise ValueError('Unexpected detector weights.')
        for name, (shape, dtype) in layout.items():
            with archive.open(name+'.npy') as f:
                if (np.lib.format.read_magic(f) != (1, 0)
                        or np.lib.format.read_array_header_1_0(f) != (shape, False, dtype)):
                    raise ValueError('Incompatible detector tensor.')
                size = int(np.prod(shape)) * dtype.itemsize
                raw = f.read(size+1)
                if len(raw) != size:
                    raise ValueError('Invalid detector tensor length.')
                a = np.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)
                if name.endswith(('running_var', 'num_batches_tracked')) and (a < 0).any():
                    raise ValueError('Invalid detector normalization statistics.')
                tensors[name] = torch.from_numpy(a)
    if yolo.weights_id(tensors) != model_id:
        raise ValueError('The detector differs from the requested revision.')
    return tensors


def _digest(folder, key):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError('Invalid compiled model directory.')
    h = sha256(key.encode())
    for item in sorted(folder.rglob('*')):
        if item.is_symlink() or not (item.is_file() or item.is_dir()):
            raise ValueError('Unexpected item in compiled model.')
        if item.is_file():
            h.update(json.dumps([str(item.relative_to(folder)), item.stat().st_size]).encode())
            with item.open('rb') as f:
                for chunk in iter(lambda: f.read(1024*1024), b''):
                    h.update(chunk)
    return h.hexdigest()


def _forward(model, tiles):
    out = model.predict({'tiles': tiles})['out']
    if (out.shape != _OUTPUT or out.dtype != np.float32 or not np.isfinite(out).all()
            or out[:, 4].min() < 0 or out[:, 4].max() > 1):
        raise ValueError('Invalid Core ML detector output.')
    return out


class Worker:
    """One serialized helper per local picker. Only numeric snapshots cross processes."""

    def __init__(self, cache_dir):
        import coremltools as ct
        self.ct = ct
        self.root = Path(cache_dir)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.is_symlink() or self.root.stat().st_uid != os.getuid() or self.root.stat().st_mode & 0o077:
            raise ValueError('Use a private, user-owned Core ML cache directory.')
        self.key = _platform_key(ct)
        self.model = self.model_id = self.exporter = self.layout = None

    def _open(self, entry):
        folder, checksum = entry/'detector.mlmodelc', entry/'sha256'
        if (checksum.is_symlink() or not checksum.is_file() or checksum.stat().st_size != 64
                or _digest(folder, entry.name) != checksum.read_text()):
            raise ValueError('Invalid compiled detector cache.')
        model = self.ct.models.CompiledMLModel(str(folder), compute_units=self.ct.ComputeUnit.CPU_AND_NE)
        _forward(model, np.zeros(_INPUT, np.float32))
        os.utime(entry)
        return model

    def _build(self, entry, weights_path, model_id):
        if self.layout is None:
            self.layout = {k:(tuple(v.shape), v.numpy().dtype)
                           for k, v in yolo.make_empty('cpu').state_dict().items()}
        state = _read_weights(weights_path, self.layout, model_id)
        if self.exporter is None:
            from metal_export import Exporter
            self.exporter = Exporter()
        with TemporaryDirectory(dir=self.root) as temp:
            stage, package = Path(temp)/'cache', Path(temp)/'detector.mlpackage'
            stage.mkdir(mode=0o700)
            compiled = stage/'detector.mlmodelc'
            self.exporter.save(state, package)
            self.ct.utils.compile_model(str(package), destination_path=str(compiled))
            (stage/'sha256').write_text(_digest(compiled, entry.name))
            # Loading from a temporary URL would lose Core ML's specialization cache.
            stage.rename(entry)

    def _trim(self, keep):
        entries = [p for p in self.root.iterdir() if p != keep and _ENTRY.fullmatch(p.name)
                   and not p.is_symlink() and p.is_dir()]
        for old in sorted(entries, key=lambda p: p.stat().st_mtime_ns, reverse=True)[_LIMIT-1:]:
            shutil.rmtree(old, ignore_errors=True)

    def prepare(self, model_id, weights_path=None):
        if not isinstance(model_id, str) or not re.fullmatch('[0-9a-f]{64}', model_id):
            raise ValueError('Invalid detector ID.')
        if self.model_id == model_id:
            return True
        entry = self.root / ('ane-'+sha256((self.key+model_id).encode()).hexdigest())
        if entry.is_symlink():
            raise ValueError('Invalid Core ML cache entry.')
        if entry.is_dir():
            try:
                self.model = self._open(entry)
            except Exception:
                # A damaged file or incompatible specialization is a recoverable miss.
                shutil.rmtree(entry)
            else:
                self.model_id = model_id
                return True
        if weights_path is None:
            return False
        self._build(entry, weights_path, model_id)
        try:
            self.model = self._open(entry)
        except Exception:
            shutil.rmtree(entry)
            raise
        self.model_id = model_id
        self._trim(entry)
        return True

    def predict(self, model_id, tiles):
        if self.model is None or model_id != self.model_id:
            raise ValueError('The requested Core ML detector is not ready.')
        if tiles.shape != _INPUT or tiles.dtype != np.float32 or not tiles.flags.c_contiguous:
            raise ValueError('Expected eight contiguous 320-pixel RGB tiles.')
        return _forward(self.model, tiles)
