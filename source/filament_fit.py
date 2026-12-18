# SPDX-License-Identifier: AGPL-3.0-only
"""Train from field one only. Cache predictions atomically and retain the latest maps in memory."""
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from zipfile import BadZipFile

import numpy as np

import gpu_scheduler
from filament_model import Frame, Ridge, detect, learn, prior_profile, trace
from filament_metrics import compare, aggregate

DEFAULT_THRESHOLD = .65
REVISION = 'oriented-v2'
NETWORKS = ('cnn', 'yolo')


def network(method):
    """The neural engines share a dense centreline and axial angle interface."""
    if method == 'cnn':
        import filament_cnn
        return filament_cnn
    if method == 'yolo':
        import filament_yolo
        return filament_yolo
    raise ValueError('Unknown filament network')


def reduced(record):
    return {k:v for k,v in record.items() if k not in ('errors_A','angles_deg')}


def evaluate(predictions, config, threshold):
    fields = config['fields']
    if config.get('production') and not any(row.get('refs') for row in fields):
        # An unlabelled review is not a negative reference set. Count actual
        # export centres and avoid constructing spatial matches on empty data.
        def counts(traces):
            record = reduced(aggregate([]))
            for t in traces:
                if t['score'] >= threshold:
                    record['pred_traces'] += 1
                    record['pred_segments'] += len(t['points'])
                    record['pred_length_A'] += float(np.linalg.norm(
                        np.diff(t['points'],axis=0),axis=1).sum())*fields[0]['psize']
            return record
        results = [counts(row) for row in predictions]
        summary = reduced(aggregate([]))
        for name in ('pred_traces','pred_segments','pred_length_A'):
            summary[name] = sum(r[name] for r in results[1:])
        return summary, results
    results = []
    for row, predicted in zip(fields, predictions, strict=True):
        picked = [t for t in predicted if t['score'] >= threshold]
        results.append(compare(picked, row.get('refs',[]), psize=row['psize'],
                               diameter=config['diameter'],spacing=config['spacing']))
    return reduced(aggregate(results[1:])), [reduced(r) for r in results]


class Fitter:
    def __init__(self, folder, config, *, device='cpu', library=None):
        self.folder = Path(folder)
        self.device = device
        self.library = library
        self.psize = config['fields'][0]['psize']
        self.width = config['diameter']/self.psize
        self.step = config['spacing']/self.psize
        self.images = [m['sha256'] for m in config['fields']]
        self.frames = {}
        self.ridges = {}
        self.cache = self.folder/'fits'
        self.cache.mkdir(exist_ok=True)

    def _training_key(self, labels, method, start_model):
        identity = network(method).training_key(self.images[0],labels,self.width)
        if start_model is None:
            return identity  # Preserve existing checkpoints and benchmark presets.
        if not isinstance(start_model,str) or not re.fullmatch('[a-f0-9]{64}',start_model):
            raise ValueError('Invalid starting model ID')
        return hashlib.sha256(json.dumps([identity,start_model]).encode()).hexdigest()

    def key(self, labels, method='filter', *, start_model=None):
        if start_model is not None and method!='yolo':
            raise ValueError('Saved starting weights require filament YOLO')
        if method in NETWORKS:
            identity = self._training_key(labels,method,start_model)
            return hashlib.sha256(json.dumps([REVISION,method+'-link-v1',identity,self.images,
                                               self.step]).encode()).hexdigest()[:24]
        if method!='filter':
            raise ValueError('Unknown filament model')
        data = [REVISION, self.images, self.step, self.width,
                [[t['kind'],t['points']] for t in labels]]
        return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()[:24]

    def frame(self, i):
        if i not in self.frames:
            im = np.load(self.folder/f'{i}.npy',allow_pickle=False)
            if hashlib.sha256(im.tobytes()).hexdigest()!=self.images[i]:
                raise ValueError(f'Image {i+1} changed')
            self.frames[i] = Frame.prepare(im, self.width)
        return self.frames[i]

    def yolo_fit_issue(self, labels):
        """No pretrained backbone is needed to restore a saved fit."""
        ok, reason = network('yolo').availability(self.device)
        if ok or (self.cache/self.key(labels,'yolo')/'result.json').is_file():
            return None
        return reason

    def fit(self, labels, *, force=False, method='filter', pretrained=None, device=None, start_model=None):
        if start_model is not None and pretrained is not None:
            raise ValueError('Choose a starting model or a fitted checkpoint')
        key = self.key(labels,method=method,start_model=start_model)
        path = self.cache/key
        path.mkdir(exist_ok=True)
        record = path/'result.json'
        if pretrained is not None and method not in NETWORKS:
            raise ValueError('Pretrained weights require a filament network')
        if not force and pretrained is None and record.is_file():
            return self.load(key)
        t = time.perf_counter()
        if method in NETWORKS:
            engine = network(method)
            device = self.device if device is None else device
            training = self._training_key(labels,method,start_model)
            if pretrained is not None:
                source = Path(pretrained)
                info = json.loads(source.with_suffix('.json').read_text())
                if info['training_key']!=training:
                    raise ValueError(f'The {method.upper()} checkpoint belongs to different training data')
                with gpu_scheduler.slot():
                    net = engine.restore(source,device=device)
            elif start_model is not None:
                if self.library is None:
                    raise ValueError('No filament model library configured')
                with gpu_scheduler.slot(trim=True):
                    initial = self.library.load('filament',start_model,engine.create(device))
                    if labels:
                        net,info = engine.train(self.frame(0),labels,device=device,initial=initial)
                    else:
                        # Preview with unchanged parameters. Recalibrate on field 1
                        # and trace at the target width and spacing as for a new fit.
                        net = initial.eval().requires_grad_(False)
                        info = dict(steps=0,recipe=engine.RECIPE)
                info.update(training_key=training,start_model=start_model)
            else:
                with gpu_scheduler.slot(trim=True):
                    net,info = engine.train(self.frame(0),labels,device=device)
                info['training_key'] = training
            engine.save(path/'weights.tmp',net)
            digest = hashlib.sha256((path/'weights.tmp').read_bytes()).hexdigest()
            (path/'weights.tmp').replace(path/'weights.npz')
            extra = dict(training=info,weights_sha256=digest)
        else:
            profile = learn(self.frame(0),labels) if labels else prior_profile()
            extra = dict(profile=profile.tolist())
        fit_time = time.perf_counter()-t
        predictions = []
        self.ridges.clear()
        timings = []
        for i in range(len(self.images)):
            start = time.perf_counter()
            frame = self.frame(i)
            ready = time.perf_counter()
            if method in NETWORKS:
                with gpu_scheduler.slot():
                    out = engine.outputs(net,frame)
                if i==0:
                    extra['levels'] = engine.calibration(frame,out)
                ridge = engine.ridge(frame,out,extra['levels'])
            else:
                ridge = detect(frame, profile)
            detected = time.perf_counter()
            predictions.append(trace(ridge, self.step))
            traced = time.perf_counter()
            self.ridges[key,i] = ridge
            timings.append(dict(prep=ready-start,detect=detected-ready,trace=traced-detected))
        result = dict(key=key,method=method,**extra,predictions=predictions,timings=timings,
                      fit_time=fit_time,total=time.perf_counter()-t)
        tmp = path/'result.tmp'
        tmp.write_text(json.dumps(result,allow_nan=False,separators=(',',':')))
        tmp.replace(record)
        return result

    def load(self, key):
        path = self.cache/key
        result = json.loads((path/'result.json').read_text())
        if result.get('method') in NETWORKS:
            if hashlib.sha256((path/'weights.npz').read_bytes()).hexdigest()!=result['weights_sha256']:
                raise ValueError(f"Filament {result['method'].upper()} weight checksum mismatch")
        return result

    def _ridge_path(self, key, i, result):
        identity = [REVISION, self.images[i], self.width, result['weights_sha256'], result['levels']]
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
        return self.cache/key/f'ridge-{i}-{digest}.npz'

    def prime_join_cache(self, key):
        """Optionally bundle dense maps with a saved YOLO fit for offline review."""
        result = self.load(key)
        if result.get('method') != 'yolo':
            raise ValueError('Join maps require a YOLO fit')
        for i in range(len(self.images)):
            path = self._ridge_path(key, i, result)
            ridge = self.ridge(key, i)
            with TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp)/path.name
                np.savez(staged,score=ridge.score,angle=ridge.angle)
                staged.replace(path)

    def ridge(self, key, i):
        if (key,i) not in self.ridges:
            if self.ridges and next(iter(self.ridges))[0] != key:
                self.ridges.clear()
            result = self.load(key)
            frame = self.frame(i)
            if result.get('method') == 'yolo':
                try:
                    with np.load(self._ridge_path(key,i,result),allow_pickle=False) as f:
                        score, angle = f['score'], f['angle']
                    if all(a.shape == frame.pixels.shape and a.dtype.kind == 'f' and
                           np.isfinite(a).all() for a in (score,angle)):
                        ridge = Ridge(score,angle,frame.scale,frame.width,pixels=frame.pixels)
                        self.ridges[key,i] = ridge
                        return ridge
                except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
                    pass  # Optional missing or incomplete cache. Use the verified weights.
            if result.get('method') in NETWORKS:
                engine = network(result['method'])
                with gpu_scheduler.slot():
                    net = engine.restore(self.cache/key/'weights.npz',device=self.device)
                    out = engine.outputs(net,frame)
                self.ridges[key,i] = engine.ridge(frame,out,result['levels'])
            else:
                self.ridges[key,i] = detect(frame,np.asarray(result['profile']))
        return self.ridges[key,i]
