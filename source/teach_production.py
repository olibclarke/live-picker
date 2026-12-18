# SPDX-License-Identifier: AGPL-3.0-only
"""Freeze a scored Teach B revision and replay its centre picker in batch jobs.

Input planes must already be on the sample grid, using the recorded raw or
denoised source. The caller verifies source, bin and pitch against the manifest.
Returned coordinates are pixel indices suitable for batch_runner._row.
"""
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

import teach_unet as unet

_COUNTS = ('positives', 'negatives', 'fields', 'strokes', 'regions')
_HEADER = {'version', 'identity', 'labels_sha256', 'model_id', 'recipe', 'input',
           'diameter', 'diameter_px', 'psize_A', *_COUNTS}
FIELD_RECIPE = 'all-fields-160'
_FIELD_KEYS = {'scale_fraction','background_weight'}
PU_RECIPE = 'pu-fields-160'
_PU_KEYS = {'scale_fraction','expected_count'}


def _recipe_keys(meta):
    if meta.get('recipe') == unet.RECIPE:
        return set()
    if (meta.get('recipe') == FIELD_RECIPE and meta.get('scale_fraction') == 2/3
            and meta.get('background_weight') == .05):
        return _FIELD_KEYS
    if (meta.get('recipe') == PU_RECIPE and meta.get('scale_fraction') == 2/3
            and type(meta.get('expected_count')) is int and 1<=meta['expected_count']<=10000):
        return _PU_KEYS
    raise ValueError('Unknown U-Net recipe or invalid field training settings')


def _cached(session, model_id):
    engine = session.engines.get(session.unet_key)
    if engine is not None and isinstance(model_id, str):
        for net, info in engine._models.values():
            if info['model_id'] == model_id:
                return net
    return None


def has_weights(session, model_id):
    """Peak lists can outlive their networks or survive an input switch."""
    return _cached(session, model_id) is not None


def _check_weights(weights, model_id):
    # Same parameter order and contiguous float32 bytes as UNetEngine.score.
    digest = sha256()
    for w in weights.values():
        if w.dtype != np.float32 or not np.isfinite(w).all():
            raise ValueError('Invalid Teach weights')
        digest.update(np.ascontiguousarray(w))
    if digest.hexdigest() != model_id:
        raise ValueError('Teach weights differ from the reviewed model')


def snapshot(session, folder, *, version, input_kind, model_id):
    """Call on the session's serial worker. Never fit, reload images or edit labels."""
    src = session.source
    if type(version) is not int or version != session.version:
        raise ValueError('Teaching annotations changed. Review the current model first.')
    if input_kind not in src.sources or input_kind != session.model_input:
        raise ValueError('Score the selected model input first.')
    net = _cached(session, model_id)
    # Match TeachingSession.score's effective training state. In particular, an
    # undo can select a previously scored revision other than the last fit.
    labels = session.label_digest('B')
    info = next((info for (kind, engine, _, diameter, key), (_, info) in session.scores.items()
                 if kind == input_kind and engine == session.unet_key and diameter == src.diameter
                 and key == labels and info.get('model_id') == model_id), None)
    preview = session.preview_unet
    if (net is None or not info or not info.get('trained') or not preview
            or preview['model_id'] != model_id or preview['version'] != version
            or preview['input'] != input_kind or preview['pu_count'] != session.pu_count
            or info.get('expected_count') != session.pu_count
            or (info['recipe'] == PU_RECIPE) != (session.pu_count is not None)):
        raise ValueError('Score the current U-Net and review its picks before launch.')
    meta = dict(version=version, identity=src.identity, labels_sha256=labels,
                model_id=model_id, recipe=info['recipe'], input=input_kind,
                diameter=src.diameter*src.pixel, diameter_px=src.diameter, psize_A=src.pixel,
                **{k: info[k] for k in (*_COUNTS,*sorted(_recipe_keys(info)))})
    weights = {k: v.detach().cpu().contiguous().numpy() for k, v in net.state_dict().items()}
    _check_weights(weights, model_id)
    # Publish only a complete checkpoint. Never replace an existing batch model.
    with NamedTemporaryFile(dir=folder) as tmp:
        np.savez(tmp, metadata=json.dumps(meta, allow_nan=False), **weights)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, Path(folder)/'model.npz')
    return meta


def load(folder, meta, device):
    """Restore a fixed model without access to any teaching session or images."""
    from teach_session import peaks

    device = torch.device(device)
    net = unet.create().eval().requires_grad_(False)
    expected = net.state_dict()
    with np.load(Path(folder)/'model.npz', allow_pickle=False) as archive:
        if set(archive.files) != set(expected) | {'metadata'}:
            raise ValueError('Invalid Teach checkpoint')
        saved = json.loads(archive['metadata'].item())
        if (not isinstance(saved, dict) or set(saved) != _HEADER | _recipe_keys(saved)
                or not isinstance(meta, dict) or _recipe_keys(meta)!=_recipe_keys(saved)
                or any(meta.get(k) != v for k, v in saved.items())
                or saved['input'] not in ('raw','denoised')):
            raise ValueError('Teach checkpoint does not match the batch settings')
        weights = {k: archive[k] for k in expected}
    if any(w.shape != expected[k].shape for k, w in weights.items()):
        raise ValueError('Unexpected Teach weight shape')
    _check_weights(weights, saved['model_id'])
    net.load_state_dict({k: torch.from_numpy(w) for k, w in weights.items()})
    net.to(device)
    diameter = saved['diameter_px']
    # Keep the reviewed peak spacing separate from the CNN's sampling scale.
    learn = diameter*2/3 if saved['recipe']==FIELD_RECIPE else diameter
    if saved['recipe']==PU_RECIPE:
        learn = diameter*saved['scale_fraction']

    def predict(a, threshold):
        if (not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.float32
                or not a.size or not np.isfinite(a).all() or not a.std()):
            raise ValueError('Expected a finite nonconstant float32 image')
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError('Invalid Teach cutoff')
        policy = (torch.backends.cudnn.flags(enabled=True, benchmark=False,
                  deterministic=True, allow_tf32=False) if device.type == 'cuda' else nullcontext())
        with policy:
            heat = unet._predict(net, unet._image(a, learn), a.shape)
        # Teach centres start at .5. _row adds .5 when mapping to native pixels.
        return [dict(x=p['x']-.5, y=p['y']-.5, score=p['score'])
                for p in peaks(heat, diameter) if p['score'] >= threshold]

    return predict
