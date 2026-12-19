# SPDX-License-Identifier: AGPL-3.0-only
"""Train from field one only. Cache predictions atomically and retain the latest maps in memory."""
import gzip
import hashlib
import json
import logging
from pathlib import Path
import re
from tempfile import TemporaryDirectory, mkdtemp
import time
from zipfile import BadZipFile
import zlib

import numpy as np

import gpu_scheduler
from filament_model import Frame, Ridge, detect, learn, prior_profile, trace
from filament_metrics import compare, aggregate

DEFAULT_THRESHOLD = .65
REVISION = 'oriented-v2'
NETWORKS = ('cnn', 'yolo')


class DamagedFit(ValueError):
    """A reviewed checkpoint cannot be verified. Never train during recovery."""


def _record_bytes(result):
    return json.dumps(result,allow_nan=False,separators=(',',':')).encode()


def _replace(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp)/path.name
        staged.write_bytes(data)
        staged.replace(path)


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

    def _training_key(self, labels, method, start_model, update=None, fused=False):
        engine = network(method)
        identity = engine.training_key(self.images[0],labels,self.width)
        if update is not None or fused:
            # A short continuation and a fresh fit can have identical labels.
            recipe = [identity,update,engine.UPDATE_STEPS,engine.UPDATE_RATE,fused]
            identity = hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
        if start_model is None:
            return identity  # Preserve existing checkpoints and benchmark presets.
        if not isinstance(start_model,str) or not re.fullmatch('[a-f0-9]{64}',start_model):
            raise ValueError('Invalid starting model ID')
        return hashlib.sha256(json.dumps([identity,start_model]).encode()).hexdigest()

    def key(self, labels, method='filter', *, start_model=None, update=None, mixed=False, fused=False):
        if (start_model is not None or update is not None or mixed or fused) and method!='yolo':
            raise ValueError('These fit options require filament YOLO')
        if method in NETWORKS:
            identity = self._training_key(labels,method,start_model,update,fused)
            if mixed:
                identity += '/mixed-fp16-v1'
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

    def _previous(self, labels, start_model, update, engine, device):
        key,n = update['key'],update['count']
        if not re.fullmatch('[a-f0-9]{24}',key) or type(n) is not int or not 0<n<len(labels):
            raise ValueError('Invalid filament update parent')
        parent = self.load(key)
        info = parent['training']
        prefix = labels[:n]
        expected = self._training_key(prefix,'yolo',start_model,info.get('update'),info.get('fused',False))
        if (parent['method']!='yolo' or parent['weights_sha256']!=update['sha256']
                or info['training_key']!=expected or not engine.can_update(prefix,labels,provisional=True)):
            raise ValueError('Cannot continue this filament fit. Restore its original training settings.')
        return engine.restore(self.cache/key/'weights.npz',device=device),prefix

    def _preview(self, labels, start_model, parent, visible, mixed, on_field, device):
        """Score just the requested image from the short fit. No checkpoint or cached maps."""
        engine = network('yolo')
        first = self.frame(0)
        with gpu_scheduler.slot(trim=True,device=device):
            previous = self._previous(labels,start_model,parent,engine,device)
            net,_ = engine.train(first,labels,device=device,previous=previous,provisional=True)
            out = engine.outputs(net,first,mixed=mixed)
            levels = engine.calibration(first,out)
            frame = self.frame(visible)
            if visible:
                out = engine.outputs(net,frame,mixed=mixed)
        ridge = engine.ridge(frame,out,levels)
        on_field('provisional',visible,trace(ridge,self.step),ridge)

    def fit(self, labels, *, force=False, method='filter', pretrained=None, device=None, damaged_key=None,
            start_model=None, update=None, mixed=False, fused=False, visible=0, parent=None, on_field=None):
        if start_model is not None and pretrained is not None:
            raise ValueError('Choose a starting model or a fitted checkpoint')
        key = self.key(labels,method=method,start_model=start_model,update=update,mixed=mixed,fused=fused)
        path = self.cache/key
        path.mkdir(exist_ok=True)
        record = path/'result.json'
        if pretrained is not None and method not in NETWORKS:
            raise ValueError('Pretrained weights require a filament network')
        if not force and pretrained is None:
            if key!=damaged_key and record.is_file():
                return self.load(key)
            if method in NETWORKS and (record.exists() or (path/'weights.npz').exists()):
                # Only a user-requested fit reaches this point. Preserve an
                # incomplete previous attempt, even if training now fails.
                path.rename(Path(mkdtemp(dir=self.cache,prefix='damaged-'))/key)
                path.mkdir()
        if parent is not None and on_field and method=='yolo':
            try:
                self._preview(labels,start_model,parent,visible,mixed,on_field,
                              self.device if device is None else device)
            except Exception:
                # A missing old checkpoint, for example, cannot invalidate a fresh full fit.
                logging.getLogger(__name__).warning('Skipping filament preview',exc_info=True)
        t = time.perf_counter()
        if method in NETWORKS:
            engine = network(method)
            device = self.device if device is None else device
            training = self._training_key(labels,method,start_model,update,fused)
            if pretrained is not None:
                source = Path(pretrained)
                info = json.loads(source.with_suffix('.json').read_text())
                if info['training_key']!=training:
                    raise ValueError(f'The {method.upper()} checkpoint belongs to different training data')
                with gpu_scheduler.slot(device=device):
                    net = engine.restore(source,device=device)
            elif update is not None:
                with gpu_scheduler.slot(trim=True,device=device):
                    previous = self._previous(labels,start_model,update,engine,device)
                    net,info = engine.train(self.frame(0),labels,device=device,previous=previous,
                                            provisional=True)
                info.update(training_key=training,start_model=start_model,update=update)
            elif start_model is not None:
                if self.library is None:
                    raise ValueError('No filament model library configured')
                with gpu_scheduler.slot(trim=True,device=device):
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
                with gpu_scheduler.slot(trim=True,device=device):
                    net,info = engine.train(self.frame(0),labels,device=device)
                info['training_key'] = training
            if fused:
                info['fused'] = True
            engine.save(path/'weights.tmp',net)
            digest = hashlib.sha256((path/'weights.tmp').read_bytes()).hexdigest()
            (path/'weights.tmp').replace(path/'weights.npz')
            extra = dict(training=info,weights_sha256=digest)
            if mixed:
                extra['mixed'] = True
        else:
            profile = learn(self.frame(0),labels) if labels else prior_profile()
            extra = dict(profile=profile.tolist())
        fit_time = time.perf_counter()-t
        predictions = [None]*len(self.images)
        self.ridges.clear()
        timings = [None]*len(self.images)
        # Calibration must always use the training image. When the user is on
        # a different field, defer tracing field 0 and reuse its network output.
        order = list(range(len(self.images)))
        if visible and method=='yolo':
            with gpu_scheduler.slot(device=device):
                first_out = engine.outputs(net,self.frame(0),mixed=mixed)
            extra['levels'] = engine.calibration(self.frame(0),first_out)
            order.insert(0,order.pop(visible))
        for i in order:
            start = time.perf_counter()
            frame = self.frame(i)
            ready = time.perf_counter()
            if method in NETWORKS:
                if i==0 and 'levels' in extra:
                    out = first_out
                else:
                    with gpu_scheduler.slot(device=device):
                        out = engine.outputs(net,frame,mixed=mixed)
                    if i==0:
                        extra['levels'] = engine.calibration(frame,out)
                ridge = engine.ridge(frame,out,extra['levels'])
            else:
                ridge = detect(frame, profile)
            detected = time.perf_counter()
            predictions[i] = trace(ridge,self.step)
            traced = time.perf_counter()
            self.ridges[key,i] = ridge
            timings[i] = dict(prep=ready-start,detect=detected-ready,trace=traced-detected)
            if on_field:
                on_field('full',i,predictions[i],ridge)
        result = dict(key=key,method=method,**extra,predictions=predictions,timings=timings,
                      fit_time=fit_time,total=time.perf_counter()-t)
        _replace(record,_record_bytes(result))
        return result

    def pin(self, result):
        """Journal both identities and keep an exact, compact copy of reviewed paths.

        Re-scoring on different hardware can shift a predicted centre or a
        borderline cutoff. Restore the original predictions byte for byte.
        """
        data = _record_bytes(result)
        path = self.cache/result['key']
        digest = hashlib.sha256(data).hexdigest()
        _replace(path/'reviewed.json.gz',gzip.compress(data,compresslevel=1))
        return dict(weights_sha256=result['weights_sha256'],result_sha256=digest)

    def load(self, key, *, weights_sha256=None, result_sha256=None):
        path = self.cache/key
        record = path/'result.json'
        restore = False
        if result_sha256 is not None:
            try:
                data = record.read_bytes()
            except FileNotFoundError:
                data = b''
            if hashlib.sha256(data).hexdigest()!=result_sha256:
                try:
                    data = gzip.decompress((path/'reviewed.json.gz').read_bytes())
                except (EOFError,gzip.BadGzipFile,zlib.error) as exc:
                    raise DamagedFit('Damaged filament prediction backup') from exc
                if hashlib.sha256(data).hexdigest()!=result_sha256:
                    raise DamagedFit('Filament prediction checksum mismatch')
                restore = True
        else:
            data = record.read_bytes()
        result = json.loads(data)
        if not isinstance(result,dict) or result.get('key')!=key:
            raise DamagedFit('Invalid filament result')
        if weights_sha256 is not None and result.get('weights_sha256')!=weights_sha256:
            raise DamagedFit('Filament checkpoint differs from the reviewed fit')
        if result.get('method') in NETWORKS:
            if hashlib.sha256((path/'weights.npz').read_bytes()).hexdigest()!=result['weights_sha256']:
                raise DamagedFit(f"Filament {result['method'].upper()} weight checksum mismatch")
        if restore:
            _replace(record,data)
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
                with gpu_scheduler.slot(device=self.device):
                    net = engine.restore(self.cache/key/'weights.npz',device=self.device)
                    out = engine.outputs(net,frame,mixed=result.get('mixed',False))
                self.ridges[key,i] = engine.ridge(frame,out,result['levels'])
            else:
                self.ridges[key,i] = detect(frame,np.asarray(result['profile']))
        return self.ridges[key,i]
