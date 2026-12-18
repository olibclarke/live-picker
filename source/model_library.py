# SPDX-License-Identifier: AGPL-3.0-only
"""Private model snapshots. Journal entries refer to immutable weight hashes."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory, NamedTemporaryFile
from threading import RLock
from zipfile import BadZipFile

import numpy as np

_LOCK = RLock()
_ID = re.compile('[0-9a-f]{64}')
MAX_MODEL_BYTES = 16 * 1024**2
_MAX_HEADER = 128 * 1024
_FORMAT = 'live-picker-v1'
_SHARED = ('name','id','mode','recipe','input','diameter_A')
_PROJECTION = 'rejection_projection'
_PROJECTION_SHAPE = (65, 449)  # feature mean + 64 kernel bases, 448 channels + coefficient


def restore_optional_projection(net, keys, *, mode='particle'):
    """Add the one supported optional particle buffer. Legacy IDs exclude it."""
    if _PROJECTION not in keys:
        return
    import torch
    if mode != 'particle':
        raise ValueError('Rejection projection requires a particle model.')
    if hasattr(net, _PROJECTION):
        buf = dict(net.named_buffers()).get(_PROJECTION)
        if buf is None or buf.shape != _PROJECTION_SHAPE or buf.dtype != torch.float32:
            raise ValueError('Invalid particle rejection projection.')
        return
    net.register_buffer(_PROJECTION, torch.zeros(_PROJECTION_SHAPE, dtype=torch.float32,
                                                device=next(net.parameters()).device))


def _name(value):
    if not isinstance(value, str) or not value.isprintable() or not 1 <= len(value.strip()) <= 64:
        raise ValueError('Enter a model name with 1 to 64 printable characters.')
    return value.strip()


def _recipe(mode):
    if mode == 'particle':
        from teach_yolo import RECIPE
    elif mode == 'filament':
        from filament_yolo import RECIPE
    else:
        raise ValueError('Unknown model type.')
    return RECIPE


def _network(mode):
    """Build the installed architecture on CPU, without fetching factory weights."""
    if mode == 'particle':
        from teach_yolo import make_empty
        return make_empty('cpu')
    if mode == 'filament':
        from filament_yolo import create
        return create('cpu')
    raise ValueError('Unknown model type.')


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _layout(net):
    # The two picker architectures use only FP32 parameters and int64 counters.
    # Generate the entire SafeTensors layout locally. No input dimensions, dtype
    # strings, or byte offsets from a file are used to allocate or index arrays.
    arrays = {}
    header = {}
    pos = 0
    for name, tensor in sorted(net.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        dtype = {'<f4':'F32', '<i8':'I64'}.get(array.dtype.str)
        if not dtype:
            raise ValueError('Unsupported tensor format for model transfer.')
        header[name] = dict(dtype=dtype, shape=list(array.shape), data_offsets=[pos,pos+array.nbytes])
        arrays[name] = array
        pos += array.nbytes
    return arrays,header,pos


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate fields in the model file.')
    return obj


def _unpack(mode, data):
    """Read only the versioned Live Picker subset of SafeTensors."""
    import torch
    import teach_yolo
    if not isinstance(data, bytes) or not 8 < len(data) <= MAX_MODEL_BYTES:
        raise ValueError('Choose a Live Picker model file up to 16 MiB.')
    n = int.from_bytes(data[:8], 'little')
    try:
        if not 0 < n <= _MAX_HEADER or n+8 >= len(data) or data[8:9] != b'{':
            raise ValueError
        header = json.loads(data[8:8+n].decode('utf8'), object_pairs_hook=_unique_object)
        meta = header.pop('__metadata__')
        if (not isinstance(meta,dict) or set(meta) != {*_SHARED,'format','checksum'}
                or not all(isinstance(v,str) for v in meta.values()) or meta['format'] != _FORMAT
                or not _ID.fullmatch(meta['id']) or _name(meta['name']) != meta['name']
                or meta['input'] not in ('raw','denoised') or meta['mode'] not in ('particle','filament')):
            raise ValueError
        diameter = float(meta['diameter_A'])
        if not math.isfinite(diameter) or diameter <= 0:
            raise ValueError
        encoded_layout = _json(header)
    except (ValueError, KeyError, OverflowError, RecursionError) as exc:
        raise ValueError('Invalid file. Import a .safetensors model exported from Live Picker.') from exc
    checksum = meta.pop('checksum')
    if sha256(_json(meta)).hexdigest() != checksum:
        raise ValueError('Model settings failed checksum verification. Export a fresh copy.')
    if meta['mode'] != mode:
        raise ValueError('Open the '+('filament' if meta['mode']=='filament' else 'particle')+
                         ' picker to import this model.')
    if meta['recipe'] != _recipe(mode):
        raise ValueError('Incompatible model version. Check the picker versions on both machines.')
    net = _network(mode)
    restore_optional_projection(net, header, mode=mode)
    arrays,expected,size = _layout(net)
    if len(data) != 8+n+size or encoded_layout != _json(expected):
        raise ValueError('Model tensors do not match the installed architecture.')
    weights = {}
    for key, ref in arrays.items():
        offset = 8+n+expected[key]['data_offsets'][0]
        a = np.frombuffer(data,dtype=ref.dtype,count=ref.size,offset=offset).reshape(ref.shape)
        if key.endswith(('running_var','num_batches_tracked')) and (a < 0).any():
            raise ValueError('Invalid normalization statistics in model.')
        weights[key] = torch.from_numpy(a.copy())
    if teach_yolo.weights_id(weights) != meta['id']:
        raise ValueError('Model weights failed checksum verification. Export a fresh copy.')
    net.load_state_dict(weights,strict=True)
    return net,dict(meta,diameter_A=diameter)


def _write(folder, row):
    with NamedTemporaryFile('w', dir=folder, delete=False) as tmp:
        json.dump(row, tmp, sort_keys=True, allow_nan=False)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, folder/'meta.json')


class ModelLibrary:
    """One library per picker data root, with separate namespaces per architecture."""
    def __init__(self, root):
        self.root = Path(root)

    def _folder(self, mode, model_id=None):
        if mode not in ('particle', 'filament'):
            raise ValueError('Unknown model type.')
        directory = self.root/mode
        if self.root.is_symlink() or directory.is_symlink():
            raise ValueError('Invalid model library directory.')
        if model_id is None:
            return directory
        if not isinstance(model_id, str) or not _ID.fullmatch(model_id):
            raise ValueError('Invalid model ID.')
        folder = directory/model_id
        if folder.is_symlink():
            raise ValueError('Invalid saved model directory.')
        return folder

    def get(self, mode, model_id):
        if model_id is None:
            raise ValueError('Select a saved model.')
        folder = self._folder(mode, model_id)
        meta, weights = folder/'meta.json', folder/'weights.npz'
        if any(p.is_symlink() or not p.is_file() for p in (meta, weights)):
            raise ValueError('Saved model unavailable. Choose another starting model or the default.')
        try:
            row = json.loads(meta.read_bytes())
            if (row['id'] != model_id or row['mode'] != mode or row['recipe'] != _recipe(mode)
                    or _name(row['name']) != row['name'] or row['input'] not in ('raw','denoised')
                    or not isinstance(row['source'], str) or not math.isfinite(row['diameter_A'])
                    or row['diameter_A'] <= 0):
                raise ValueError
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise ValueError('Incompatible saved model. Choose another starting model or the default.') from exc
        return row

    def list(self, mode):
        directory = self._folder(mode)
        rows = []
        with _LOCK:
            if directory.is_dir():
                for p in directory.iterdir():
                    if _ID.fullmatch(p.name):
                        try:
                            rows.append(self.get(mode, p.name))
                        except ValueError:
                            # One incomplete or obsolete entry must not block other samples.
                            continue
        return sorted(rows, key=lambda r: r['name'].casefold())

    def _unique(self, mode, name, exclude=None):
        name = _name(name)
        if any(row['id'] != exclude and row['name'].casefold() == name.casefold()
               for row in self.list(mode)):
            raise ValueError('That model name is in use. Choose a different name.')
        return name

    def save(self, mode, name, net, *, source, input_kind, diameter_A):
        import teach_yolo
        recipe = _recipe(mode)
        if input_kind not in ('raw','denoised') or not math.isfinite(diameter_A) or diameter_A <= 0:
            raise ValueError('Invalid model input or diameter.')
        if hasattr(net, _PROJECTION):
            restore_optional_projection(net, net.state_dict(), mode=mode)
        model_id = teach_yolo.state_id(net)
        folder = self._folder(mode, model_id)
        with _LOCK:
            if folder.exists():
                raise ValueError('These weights are already saved. Select the model to rename it.')
            row = dict(id=model_id, mode=mode, name=self._unique(mode, name), recipe=recipe,
                       source=Path(str(source)).name, input=input_kind, diameter_A=float(diameter_A),
                       saved_at=datetime.now(timezone.utc).isoformat(timespec='seconds'))
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            folder.parent.mkdir(mode=0o700, exist_ok=True)
            with TemporaryDirectory(dir=folder.parent) as temp:
                stage = Path(temp)
                with (stage/'weights.npz').open('wb') as out:
                    np.savez(out, **{k:v.detach().cpu().contiguous().numpy()
                                     for k,v in net.state_dict().items()})
                    out.flush()
                    os.fsync(out.fileno())
                _write(stage, row)
                stage.rename(folder)
        return row

    def rename(self, mode, model_id, name):
        with _LOCK:
            row = self.get(mode, model_id)
            row['name'] = self._unique(mode, name, exclude=model_id)
            _write(self._folder(mode, model_id), row)
        return row

    def export_model(self, mode, model_id):
        """Share numeric weights and display settings only, excluding sample identity."""
        row = self.get(mode, model_id)
        net = self.load(mode, model_id, _network(mode))
        arrays,header,size = _layout(net)
        meta = {k:str(row[k]) for k in _SHARED}
        meta['format'] = _FORMAT
        # The ID covers tensor names, shapes, types and bytes. Bind it to the
        # display settings too, so accidental edits to either are detected.
        meta['checksum'] = sha256(_json(meta)).hexdigest()
        header['__metadata__'] = meta
        encoded = _json(header)
        encoded += b' '*(-len(encoded) % 8)
        if len(encoded) > _MAX_HEADER or 8+len(encoded)+size > MAX_MODEL_BYTES:
            raise ValueError('This model exceeds the file size limit.')
        return b''.join([len(encoded).to_bytes(8,'little'),encoded,*arrays.values()])

    def import_model(self, mode, data):
        """Validate before writing. Matching weights keep their existing local name."""
        net,meta = _unpack(mode,data)
        with _LOCK:
            rows = self.list(mode)
            for row in rows:
                if row['id'] == meta['id']:
                    self.load(mode, row['id'], net)
                    return dict(model_library=rows,model=row,duplicate=True,renamed=False)
            taken = {r['name'].casefold() for r in rows}
            name = meta['name']
            i = 2
            while name.casefold() in taken:
                suffix = f' ({i})'
                name = meta['name'][:64-len(suffix)].rstrip()+suffix
                i += 1
            row = self.save(mode,name,net,source='Imported',input_kind=meta['input'],
                            diameter_A=meta['diameter_A'])
            return dict(model_library=self.list(mode),model=row,duplicate=False,renamed=name!=meta['name'])

    def load(self, mode, model_id, net):
        """Restore tensors into a fresh network. Keep the caller's training flags."""
        import torch
        import teach_yolo
        self.get(mode, model_id)
        expected = net.state_dict()
        tensors = {}
        try:
            with np.load(self._folder(mode, model_id)/'weights.npz', allow_pickle=False) as archive:
                # Check the layout and checksum before modifying the caller's net.
                if mode == 'particle' and _PROJECTION in archive.files:
                    expected[_PROJECTION] = torch.empty(_PROJECTION_SHAPE, dtype=torch.float32)
                if len(archive.files) != len(expected) or set(archive.files) != set(expected):
                    raise ValueError('Unexpected saved model weight names.')
                for key, ref in expected.items():
                    a = archive[key]
                    if (a.shape != tuple(ref.shape) or a.dtype != torch.empty((), dtype=ref.dtype).numpy().dtype
                            or not np.isfinite(a).all()):
                        raise ValueError('Invalid saved model weight array.')
                    tensors[key] = torch.from_numpy(a)
        except (OSError, BadZipFile, EOFError, TypeError, KeyError) as exc:
            raise ValueError('Cannot read saved model weights.') from exc
        if teach_yolo.weights_id(tensors) != model_id:
            raise ValueError('Saved model weights failed checksum verification.')
        restore_optional_projection(net, tensors, mode=mode)
        net.load_state_dict(tensors, strict=True)
        return net
