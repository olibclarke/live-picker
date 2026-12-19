# SPDX-License-Identifier: AGPL-3.0-only
"""Local filament review and frozen inference on a cs_bridge sample grid.

Only field zero supplies training traces. Predict returns smoothed model paths,
without manual overrides, in binned (x,y) pixel indices. A batch writer must
use the recorded input plane and account for the native detector's bin offset.
"""
from copy import deepcopy
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from cs_bridge import positive, uid
import filament_cnn as cnn
import filament_join
import filament_native
import gpu_scheduler
from filament_fit import REVISION, NETWORKS, network
from filament_model import Frame, detect, trace
from filament_session import FilamentSession, measured, minimum_length, rejected_paths, smooth_prediction
from sample_model import local_plane


RECIPE = f'{REVISION}/{cnn.RECIPE}/curvature-v1'


def _recipe(method, join=None):
    # Preserve frozen CNN and filter runs created before YOLO was added.
    suffix = ''
    if join and join['enabled']:
        if method!='yolo':
            raise ValueError('Only a YOLO fit can join fragments')
        suffix = '/'+filament_join.RECIPE
    if method in ('filter','cnn'):
        return RECIPE
    return f'{REVISION}/{network(method).RECIPE}/curvature-v1{suffix}'


def _display(image, width, path):
    # Contrast transfer here affects only the preview JPEG.
    view = gaussian_filter(image, max(.6, .11*width))-gaussian_filter(image, .63*width)
    scale = max(1e-8, 1.4826*float(np.median(abs(view))))
    pixels = np.clip(126+34*view/scale, 0, 255).astype('uint8')
    Image.fromarray(pixels).save(path, quality=94)


def setup(sample, folder, *, input_kind, diameter, spacing, device='cpu', progress=None):
    """Prepare or verify a sample-local review. Width and spacing are in Å."""
    folder = Path(folder)
    if input_kind not in ('raw','denoised') or not sample.rows:
        raise ValueError('Select raw or denoised micrographs')
    diameter = positive(diameter, 'filament width')
    spacing = positive(spacing, 'segment spacing')
    pixel = positive(sample.psize, 'pixel size')
    width = diameter/pixel
    shape = sample.rows[0]['shape']
    if not 8 <= width <= 160 or spacing < pixel:
        raise ValueError('Check the filament width and segment spacing on this image grid')
    if len({uid(r['uid']) for r in sample.rows}) != len(sample.rows):
        raise ValueError('Repeated exposure in filament review')
    if any(r['shape'] != shape or not math.isclose(r['psize_A'], pixel, rel_tol=1e-6)
           or not r.get(input_kind) for r in sample.rows):
        raise ValueError('Choose an available source with matching dimensions and sampling')
    existing = (folder/'filaments.json').is_file()
    if (folder.is_symlink() or (folder/'benchmarks.json').exists()
            or not existing and folder.exists() and any(folder.iterdir())):
        raise ValueError('Expected a fresh folder or this sample’s filament review')
    fields = []
    cfg = dict(production=True, sample=sample.real.name, sample_identity=sample.identity,
               title=f'{sample.real.name} · Filaments', input=input_kind,
               diameter=diameter, spacing=spacing, fields=fields)
    folder.parent.mkdir(parents=True, exist_ok=True)
    # A sibling staging directory has the same relative path to sample/data.
    # Moving the entire sample after installation preserves the image links.
    with TemporaryDirectory(dir=folder.parent, prefix='.filament-') as tmp:
        stage = Path(tmp)
        if progress is not None:
            progress(0, len(sample.rows))
        for i, row in enumerate(sample.rows):
            a = local_plane(sample.data, row, input_kind)
            fields.append(dict(uid=row['uid'], shape=shape, psize=pixel,
                               name=f"Image {i+1} · {row['uid']}", refs=[],
                               sha256=sha256(a.tobytes()).hexdigest()))
            plane = sample.data/row[input_kind]
            if existing:
                if not (folder/f'{i}.npy').samefile(plane) or not (folder/f'{i}.jpg').is_file():
                    raise ValueError('Filament review images changed')
            else:
                (stage/f'{i}.npy').symlink_to(os.path.relpath(plane, stage))
                _display(a, width, stage/f'{i}.jpg')
            if progress is not None:
                progress(i+1, len(sample.rows))
        if existing:
            if json.loads((folder/'filaments.json').read_text()) != cfg:
                raise ValueError('Filament review belongs to different images or settings')
        else:
            (stage/'filaments.json').write_text(json.dumps(cfg, allow_nan=False))
            stage.rename(folder)
    return FilamentSession(folder,device=device)


def snapshot(session, folder, *, version, model_id):
    """Freeze exactly the fitted custom revision. This never refits a model."""
    session.check(dict(version=version))
    cur, model = session.current, session.model
    if (not session.production or type(version) is not int or model_id != model['key']
            or cur['model_id'] != 'custom'):
        raise ValueError('Select the current sample’s reviewed filament model')
    count = sum(t['kind']=='keep' for t in cur['trained'])
    if not count or session.pending:
        raise ValueError('Fit the latest field 1 traces before launching')
    if cur['method'] in NETWORKS:
        data = session.fitted_weights()
        with np.load(io.BytesIO(data), allow_pickle=False) as weights:
            arrays = dict(weights, levels=np.array(model['levels']))
    else:
        arrays = dict(profile=np.asarray(model['profile']))
    join = filament_join.settings(cur['join'])
    if join['enabled']:
        # Jobs may reorder exposures or supply another image for the same UID.
        # Freeze the negative paths separately from the public run metadata.
        blocked = {} if join.get('ignore_rejections') else {row['uid']:[row['sha256'],paths]
                   for row,labels in zip(session.config['fields'],cur['labels'],strict=True)
                   if (paths:=rejected_paths(labels))}
        arrays['blocked'] = json.dumps(blocked,allow_nan=False)
    meta = dict(version=version, model_id=model_id, identity=session.identity,start_model=cur.get('start_model'),
                input=session.config['input'], method=cur['method'], threshold=cur['threshold'],
                min_length_A=cur['min_length_A'], join=join,
                diameter=session.config['diameter'], spacing=session.config['spacing'],
                psize_A=session.fit.psize, shape=session.shape, trained_count=count,
                training_uid=session.config['fields'][0]['uid'], recipe=_recipe(cur['method'],join))
    if cur['method']=='yolo':
        meta['mixed'] = model.get('mixed',False)
    with NamedTemporaryFile(dir=folder) as tmp:
        np.savez(tmp, metadata=json.dumps(meta, allow_nan=False), **arrays)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.seek(0)
        meta['sha256'] = sha256(tmp.read()).hexdigest()
        os.link(tmp.name, Path(folder)/'model.npz')
    return meta


def training_picks(session, model, manifest):
    """Freeze the accepted centres from this fit, on the original sample grid.

    Only field zero trains the model. Its labels already contain the ordered
    segment centres, including any manual corrections. Do not resample them
    or apply prediction cutoffs, joining or held-out review decisions.
    """
    session.check(model)
    if (session.pending or model['identity'] != session.identity
            or model['model_id'] != session.model['key']):
        raise ValueError('Fit the latest field 1 traces before exporting training picks')
    traces = [dict(t, score=1.) for t in session.current['trained'] if t['kind']=='keep']
    if not traces:
        return None
    field = session.config['fields'][0]
    items = [row for row in manifest['images'] if row['uid']==field['uid']]
    if (len(items)!=1 or model['training_uid']!=field['uid'] or len(traces)!=model['trained_count']
            or not math.isclose(items[0]['psize_A'],session.fit.psize,rel_tol=1e-6)):
        raise ValueError('Filament training sample differs from the frozen model')
    plane = np.load(session.folder/'0.npy', allow_pickle=False)
    if sha256(plane.tobytes()).hexdigest()!=field['sha256']:
        raise ValueError('Filament training image changed after review')
    event = filament_native.encode(items[0], traces, plane, factor=manifest['bin'],
                                   diameter=model['diameter'], spacing=model['spacing'])
    filament_native.event_columns(event, set())
    return dict(manifest=deepcopy(manifest), events=[event])


def load(folder, meta, device='cpu', *, keep_curve=False, mixed=None):
    """Return predict(plane, threshold=None, *, exposure_uid=None) on the reviewed grid."""
    data = (Path(folder)/'model.npz').read_bytes()
    if sha256(data).hexdigest() != meta.get('sha256'):
        raise ValueError('Filament model checksum mismatch')
    with np.load(io.BytesIO(data), allow_pickle=False) as stored:
        settings = json.loads(stored['metadata'].item())
        # A changed environment must not silently change a reviewed fit or a
        # paused run. The optional override supports paired precision tests.
        if mixed is None:
            mixed = settings.get('mixed',False)
        floor = minimum_length(settings.get('min_length_A',0.))
        join = filament_join.settings(settings.get('join'))
        if (settings.get('recipe') != _recipe(settings['method'],join) or floor!=minimum_length(meta.get('min_length_A',0.))
                or join!=filament_join.settings(meta.get('join'))
                or any(meta.get(k)!=v for k,v in settings.items())):
            raise ValueError('Filament model differs from batch settings')
        blocked = json.loads(stored['blocked'].item()) if join['enabled'] else {}
        if settings['method'] in NETWORKS:
            import torch
            engine = network(settings['method'])
            net = engine.create(device).eval().requires_grad_(False)
            weights = {k:torch.from_numpy(stored[k]) for k in net.state_dict()}
            net.load_state_dict(weights)
            levels = stored['levels']
        else:
            net = None
            profile = stored['profile']
    width = settings['diameter']/settings['psize_A']
    step = settings['spacing']/settings['psize_A']

    def prepare_image(a):
        if (not isinstance(a,np.ndarray) or list(a.shape) != settings['shape']
                or a.dtype != np.float32 or not np.isfinite(a).all() or not a.std()):
            raise ValueError('Invalid binned filament micrograph')
        return Frame.prepare(a, width)

    def paths_from_ridge(a, threshold, exposure_uid, ridge):
        raw = [t for t in trace(ridge,step) if t['score']>=threshold]
        if join['enabled'] and len(raw)>1:
            match = blocked.get(exposure_uid)
            exclusions = match[1] if match and match[0]==sha256(a.tobytes()).hexdigest() else []
            raw = filament_join.join_fragments(raw,ridge,step,join,blocked=exclusions,keep_curve=keep_curve)
        paths = []
        for t in raw:
            path = measured(smooth_prediction(t,width,step,a.shape,keep_curve=keep_curve),
                            settings['psize_A'],settings['spacing'])
            if path['length_A']>=floor:
                paths.append(path)
        return paths

    def predict_deferred(a, threshold, frame, *, exposure_uid):
        # The caller owns the device slot. Only arrays are needed afterwards.
        out = engine.outputs(net,frame,mixed=mixed)
        return lambda: paths_from_ridge(a, threshold, exposure_uid, engine.ridge(frame, out, levels))

    def predict(a, threshold=None, *, exposure_uid=None):
        threshold = settings['threshold'] if threshold is None else threshold
        if type(threshold) not in (int,float) or not 0<=threshold<=1:
            raise ValueError('Expected a filament cutoff between zero and one')
        frame = prepare_image(a)
        if net is None:
            return paths_from_ridge(a, threshold, exposure_uid, detect(frame,profile))
        with gpu_scheduler.slot('production', device=device):
            decode = predict_deferred(a, threshold, frame, exposure_uid=exposure_uid)
        return decode()

    if net is not None:
        predict.prepare_image = prepare_image
        predict.predict_deferred = predict_deferred
    return predict
