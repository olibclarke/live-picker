# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded, sample-private calibration for the frozen pretraining detector."""
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

import gpu_scheduler


_FILE = 'rank_calibration.npz'
_MAX_BYTES = 256 * 1024**2
_MAX_FIELDS = 128
_MAX_POSITIVES = 1024
_MAX_JUNK = 3072
_SLOT_FIELDS = 16


class Subset:
    """Retain a prefix of the shuffled pretraining stream, never review fields."""
    def __init__(self):
        self.fields = []
        self.count = self.size = 0

    def add(self, image, centres, mask):
        if self.count >= _MAX_POSITIVES or len(self.fields) >= _MAX_FIELDS:
            return
        size = image.nbytes + (mask.nbytes if mask is not None else 0) + 16*len(centres)
        if self.size + size > _MAX_BYTES:
            return
        # Preserve all positions on a retained field, even if the encoder
        # subsamples them. The junk mask must exclude every known particle.
        self.fields.append((image.copy(), np.array(centres, dtype=float),
                            None if mask is None else mask.copy()))
        self.size += size
        self.count += len(centres)

    def encode(self, net, diameter, check):
        """Yield the GPU between groups so interactive requests can proceed."""
        if self.count < 8:
            return None
        import teach_ranking
        parts = []
        for start in range(0, len(self.fields), _SLOT_FIELDS):
            images, marks, masks = {}, [], {}
            for i, (image, xy, mask) in enumerate(self.fields[start:start+_SLOT_FIELDS]):
                images[i] = image
                if mask is not None:
                    masks[i] = mask
                marks.extend(dict(field=i, x=float(x), y=float(y), kind='positive') for x, y in xy)
            check()
            with gpu_scheduler.slot('production', trim=True, device=teach_ranking._device(net)):
                check()
                parts.append(teach_ranking.make_calibration(net, images, marks, masks, diameter))
            check()
        result = {k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
        # A dense final field can exceed the bank size. Keep matching statistics
        # and descriptors together and sample junk independently across groups.
        rng = np.random.default_rng(1729)
        if len(result['positives']) > _MAX_POSITIVES:
            ids = rng.choice(len(result['positives']), _MAX_POSITIVES, replace=False)
            for key in ('positives', 'target_stats'):
                result[key] = result[key][ids]
        if len(result['junk_stats']) > _MAX_JUNK:
            ids = rng.choice(len(result['junk_stats']), _MAX_JUNK, replace=False)
            result['junk_stats'] = result['junk_stats'][ids]
        return result


def _check(arrays):
    n = len(arrays['positives'])
    m = len(arrays['junk_stats'])
    shapes = dict(positives=((n, 896), np.float16), target_stats=((n, 7), np.float32),
                  junk_stats=((m, 7), np.float32))
    if (not 8 <= n <= _MAX_POSITIVES or m > _MAX_JUNK or arrays.keys() != shapes.keys()
            or any(arrays[k].shape != shape or arrays[k].dtype != dtype
                   or not np.isfinite(arrays[k]).all() for k, (shape, dtype) in shapes.items())):
        raise ValueError('Invalid pretraining calibration.')


def _digest(folder, info, data):
    binding = [1, folder.name, info['assignment'], info['model_id'], info['input_kind'],
               info['diameter_px']]
    return sha256(json.dumps(binding, allow_nan=False).encode() + data).hexdigest()


def save(folder, info, arrays):
    """Called inside the private staging directory before its atomic rename."""
    _check(arrays)
    stream = BytesIO()
    np.savez(stream, **arrays)
    data = stream.getvalue()
    path = folder/_FILE
    with path.open('xb') as f:
        path.chmod(0o600)
        f.write(data)
    return _digest(folder, info, data)


def load(folder, model_id, input_kind, diameter):
    """Use only features matching this sample, training assignment and frozen net."""
    folder = Path(folder)
    path = folder/_FILE
    manifest = folder/'pretrain.json'
    try:
        if not path.is_file() or path.is_symlink() or manifest.is_symlink():
            return None
        info = json.loads(manifest.read_bytes())
        if (info['model_id'] != model_id or info['input_kind'] != input_kind
                or not math.isclose(info['diameter_px'], diameter, rel_tol=1e-6)):
            return None
        with path.open('rb') as f:
            data = f.read(2 * 1024**2 + 1)
        if len(data) > 2 * 1024**2 or _digest(folder, info, data) != info['ranking_sha256']:
            return None
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            arrays = dict(archive)
        _check(arrays)
        return arrays
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
        # Older and incomplete samples can still rank from manual labels.
        return None
