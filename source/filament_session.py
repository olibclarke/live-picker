# SPDX-License-Identifier: AGPL-3.0-only
"""Versioned, single-writer review state for one local filament experiment."""
import base64
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import secrets

import numpy as np
from scipy.spatial import cKDTree

from filament_fit import DamagedFit, Fitter, evaluate, network, DEFAULT_THRESHOLD, NETWORKS
from filament_geometry import arc_length_A, export_rows, segment_rows
import filament_join
from filament_model import arc, follow, resample, smooth_path
from model_library import ModelLibrary


FIT_FLAGS = ('update','mixed','fused')
FIT_DIGESTS = ('weights_sha256','result_sha256')


def fit_options(snapshot):
    """Key and fit with identical settings. Old journals have no starting model."""
    options = dict(method=snapshot['method'])
    if snapshot.get('start_model') is not None:
        options['start_model'] = snapshot['start_model']
    options.update((k,snapshot[k]) for k in FIT_FLAGS if k in snapshot)
    return options


def smooth_centres(points,width,step,shape):
    return _centres(smooth_path(points,width),step,shape)


def _centres(curve,step,shape):
    return resample(curve,step).clip(0,np.array(shape[::-1])-1).tolist()


def smooth_prediction(trace,width,step,shape,*,keep_curve=False):
    """Use the same fitted centreline in review and streaming prediction."""
    if trace.get('bridges'):
        # The joint fit has already smoothed and resampled the complete path.
        return trace
    curve = smooth_path(trace['points'],width)
    result = dict(trace,points=_centres(curve,step,shape))
    if keep_curve:
        result['curve'] = curve
    return result


def rejected_paths(labels):
    """A corrected rejection also covers the proposal it replaced."""
    return [t[k] for t in labels if t['kind']=='junk' for k in ('points','replaced') if k in t]


def measured(trace, psize, spacing):
    """Decorate a copy after smoothing. Never add derived fields to fitted labels."""
    return dict(trace, length_A=arc_length_A(trace['points'],psize,spacing))


def minimum_length(value):
    if type(value) not in (int,float) or not 0<=value<=float(np.finfo(float).max):
        raise ValueError('Choose a finite nonnegative minimum length in Å')
    return float(value)


def reviewed(predictions, labels, width):
    """Preserve reviewer decisions and suppress duplicate paths, not crossings."""
    keep = [t for t in labels if t['kind']=='keep']
    if not labels:
        return list(predictions)
    trees = []
    for t in labels:
        for key in ('points','replaced'):
            if key in t:
                dense = resample(t[key],.15*width)
                trees.append((cKDTree(dense),len(dense)))
    result = list(keep)
    for t in predictions:
        dense = resample(t['points'],.15*width)
        if not any(np.sum(tree.query(dense)[0] < width*.25) >= .5*min(n,len(dense))
                   for tree,n in trees):
            result.append(t)
    return result


class FilamentSession:
    def __init__(self, folder, *, device='cpu'):
        self.folder = Path(folder)
        self.config = config = json.loads((self.folder/'filaments.json').read_text())
        fields = config['fields']
        if not fields or len({m['uid'] for m in fields})!=len(fields):
            raise ValueError('Each filament image must have its own UID')
        self.shape = fields[0]['shape']
        if any(m['shape']!=self.shape or m['psize']!=fields[0]['psize'] for m in fields):
            raise ValueError('Use matching field dimensions and pixel sizes')
        self.production = config.get('production') is True
        root = self.folder.parent.parent if self.production else self.folder
        self.library = ModelLibrary(root/'.models')
        self.fit = Fitter(self.folder, config, device=device, library=self.library)
        self.journal = self.folder/'labels.json'
        self.busy = False
        self._staging = None
        self.error = self.cached = None
        self.path_key, self.paths, self.joined = None, {}, {}
        self.identity = self.fit.key([])
        if self.production:
            # Identical pixels can have different UIDs, input roles or physical
            # sampling. Keep dedicated benchmark journal identities unchanged.
            self.identity = hashlib.sha256(json.dumps(
                [self.identity,config],sort_keys=True,allow_nan=False).encode()).hexdigest()
        self.presets = {}
        registry = self.folder/'benchmarks.json'
        default = self.read_presets(registry) if registry.is_file() else None
        self.methods = ['filter']
        for method in NETWORKS:
            if self.production or any(b['method']==method for b in self.presets.values()):
                self.methods.append(method)
        # Historical checkpoints and the drawing guide remain readable.
        # The separate, original filter/CNN study retains its own controls.
        self.fit_methods = ['yolo'] if 'yolo' in self.methods else self.methods
        self.benchmarks = [{k:b[k] for k in ('id','name','method','n','summary','threshold')}
                           for b in self.presets.values()]
        if self.journal.exists():
            data = json.loads(self.journal.read_text())
            if data['identity']!=self.identity:
                raise ValueError('Filament images or model changed. Preserve these labels in a separate session.')
            self.history, self.cursor, self.version = data['history'],data['cursor'],data['version']
            # Legacy journals describe filter fits and have no model selector.
            for snapshot in self.history:
                snapshot.setdefault('method','filter')
                snapshot.setdefault('model_id','custom')
                snapshot['min_length_A'] = minimum_length(snapshot.get('min_length_A',0.))
                snapshot['join'] = filament_join.settings(snapshot.get('join'))
        else:
            seeds = config.get('initial', [])
            snapshot = dict(labels=[[] for _ in fields], min_length_A=0., join=filament_join.settings())
            if default is not None:
                self.select(snapshot,default)
            else:
                snapshot['labels'][0] = deepcopy(seeds)
                snapshot.update(trained=deepcopy(seeds), threshold=DEFAULT_THRESHOLD, round=int(bool(seeds)),
                                method='filter',model_id='custom',key=self.fit.key(seeds))
            self.history = [snapshot]
            self.cursor, self.version = 0, secrets.randbits(46)
        migrate = (self.production and self.current['method'] in NETWORKS
                   and 'result_sha256' not in self.current)
        try:
            self.model = self.resolve(self.current)
        except DamagedFit:
            if not self.production or self.current['model_id']!='custom':
                raise
            # Keep the on-disk journal and all user labels. Start in drawing
            # mode, never train as a side effect of opening the sample.
            cur = deepcopy(self.current)
            for k in (*FIT_FLAGS,*FIT_DIGESTS):
                cur.pop(k,None)
            cur.update(damaged_key=cur.get('key'),key=self.fit.key([]),method='filter',
                       start_model=None,trained=[],round=0,join=filament_join.settings())
            self.history[self.cursor] = cur
            self.version = secrets.randbits(46)
            self.model = self.resolve(cur)
            self.error = ('Saved filament fit missing or damaged. Your labels are preserved. '
                          'Select the starting model again if needed, then choose Fit YOLO.')
        else:
            if migrate:
                self._write_journal(self.history,self.cursor,self.version)

    def read_presets(self, path):
        data = json.loads(path.read_text())
        seeds = self.config.get('initial',[])
        if not isinstance(data,dict) or not isinstance(data.get('benchmarks'),list):
            raise ValueError('Invalid filament benchmark registry')
        for item in data['benchmarks']:
            if not isinstance(item,dict):
                raise ValueError('Invalid filament benchmark')
            name, n, method = item.get('id'), item.get('n'), item.get('method')
            cutoff = item.get('threshold')
            if (not isinstance(name,str) or not name or name=='custom' or name in self.presets
                    or not isinstance(item.get('name'),str) or not isinstance(item.get('summary'),dict)
                    or type(n) is not int or not 0<=n<=len(seeds) or method not in (*NETWORKS,'filter')
                    or (method in NETWORKS and n==0)
                    or type(cutoff) not in (int,float) or not 0<=cutoff<=1
                    or self.fit.key(seeds[:n],method=method)!=item.get('key')):
                raise ValueError(f'Invalid filament benchmark or mismatched fit for {name}')
            self.presets[name] = item
        default = data.get('default')
        if not isinstance(default,str) or default not in self.presets:
            raise ValueError('Unknown default filament model')
        return default

    def select(self, snapshot, name):
        """Install the benchmark's training labels, retaining other fields."""
        if not isinstance(name,str) or name not in self.presets:
            raise ValueError('Unknown filament model')
        preset = self.presets[name]
        labels = deepcopy(self.config.get('initial',[])[:preset['n']])
        for k in (*FIT_FLAGS,*FIT_DIGESTS):
            snapshot.pop(k,None)
        snapshot['labels'][0] = labels
        snapshot.update(trained=deepcopy(labels),threshold=preset['threshold'],round=int(bool(labels)),start_model=None,
                        method=preset['method'],model_id=name,key=preset['key'],join=filament_join.settings())

    def resolve(self, snapshot, model=None, *, reload=False):
        """Validate the fit before advancing history. Presets are load-only."""
        method, name = snapshot['method'], snapshot['model_id']
        if method not in self.methods:
            raise ValueError('Unavailable filament fitting method')
        if snapshot['join']['enabled'] and method!='yolo':
            raise ValueError('Fit YOLO before joining filament fragments')
        trained = snapshot['trained']
        options = fit_options(snapshot)
        key = self.fit.key(trained,**options)
        if snapshot.get('key',key)!=key:
            raise ValueError('Mismatched filament fit key')
        if name!='custom':
            preset = self.presets.get(name)
            if not preset or preset['key']!=key or preset['method']!=method:
                raise ValueError('Filament preset differs from the saved review')
        if model is None:
            current = getattr(self,'model',None)
            if (not reload and current is not None and current['key']==key
                    and snapshot.get('result_sha256')==self.current.get('result_sha256')):
                model = current
            elif method in NETWORKS or name!='custom' or (trained and method not in self.fit_methods):
                try:
                    model = self.fit.load(key,**{k:snapshot[k] for k in FIT_DIGESTS if k in snapshot})
                except (FileNotFoundError,ValueError,KeyError) as exc:
                    raise DamagedFit(f'Missing or damaged filament fit for {name}. Restore its saved files.') from exc
            else:
                model = self.fit.fit(trained,**options)
        if (not isinstance(model,dict) or model.get('key')!=key or model.get('method','filter')!=method
                or not isinstance(model.get('training',{}),dict)
                or model.get('training',{}).get('start_model')!=snapshot.get('start_model')
                or not isinstance(model.get('predictions'),list)
                or not all(isinstance(row,list) for row in model['predictions'])
                or len(model['predictions'])!=len(self.config['fields'])):
            raise DamagedFit('Mismatched filament fit')
        if method in NETWORKS:
            if 'weights_sha256' in snapshot and model.get('weights_sha256')!=snapshot['weights_sha256']:
                raise DamagedFit('Filament weights differ from this review')
            if 'result_sha256' not in snapshot:
                # Only an intact older fit can be upgraded.
                snapshot.update(self.fit.pin(model))
        return model

    @property
    def current(self):
        return self.history[self.cursor]

    @property
    def pending(self):
        return self.fit.key(self.current['labels'][0],**fit_options(self.current))!=self.model['key']

    @property
    def can_save_model(self):
        return (not self.busy and self.current['method']=='yolo'
                and any(t['kind']=='keep' for t in self.current['trained']) and not self.pending)

    def fitted_weights(self):
        """Use the exact checkpoint reviewed, for both library and batch snapshots."""
        data = (self.fit.cache/self.model['key']/'weights.npz').read_bytes()
        if hashlib.sha256(data).hexdigest()!=self.model['weights_sha256']:
            raise ValueError('Filament weights changed after review')
        return data

    @property
    def refit_method(self):
        # The untrained filter supplies a ridge for drawing the first trace.
        # Its output must not silently become the model on the first fit.
        if 'yolo' in self.fit_methods:
            return 'yolo'
        return self.current['method']

    def commit(self, snapshot=None, *, cursor=None, model=None, reload=False):
        history = self.history
        if snapshot is not None:
            history = (history[:self.cursor+1]+[snapshot])[-51:]
            cursor = len(history)-1
        model = self.resolve(history[cursor],model,reload=reload)
        if 'key' not in history[cursor]:  # Upgrade the active legacy snapshot only after a successful load.
            history = history.copy()
            history[cursor] = dict(history[cursor],key=model['key'])
        if history[cursor]['join']['enabled']:
            # A missing map or invalid checkpoint must not leave the journal
            # pointing at an unusable selection.
            for i in range(len(model['predictions'])):
                self._paths(i,history[cursor],model)
        self._write_journal(history,cursor,self.version+1)
        self.history, self.cursor, self.version = history, cursor, self.version+1
        self.model = model
        self.error = None

    def _write_journal(self, history, cursor, version):
        data = dict(history=history,cursor=cursor,version=version,identity=self.identity)
        tmp = self.journal.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
        tmp.replace(self.journal)

    def _paths(self, i, cur, model, *, ridge=None):
        """Join score-passing raw proposals before measuring or filtering length."""
        path_key = model['key'], cur['model_id']
        if self.path_key!=path_key:
            self.paths.clear()
            self.joined.clear()
            self.path_key = path_key
        raw = [t for t in model['predictions'][i] if t['score']>=cur['threshold']]
        options = cur['join']
        if options['enabled']:
            blocked = [] if options.get('ignore_rejections') else rejected_paths(cur['labels'][i])
            tag = cur['threshold'], options, blocked
            if i in self.joined and self.joined[i][0]==tag:
                return self.joined[i][1]
            if len(raw)>1:
                if ridge is None:
                    ridge = self.fit.ridge(model['key'],i)
                raw = filament_join.join_fragments(raw,ridge,
                                                   self.fit.step,options,blocked=blocked)
        result = []
        for t in raw:
            if t.get('bridges'):
                result.append(measured(t,self.fit.psize,self.config['spacing']))
                continue
            key = i,t['id']
            if key not in self.paths:
                if cur['model_id']=='custom':
                    t = smooth_prediction(t,self.fit.width,self.fit.step,self.shape)
                self.paths[key] = measured(t,self.fit.psize,self.config['spacing'])
            result.append(self.paths[key])
        if options['enabled']:
            self.joined[i] = tag,result
        return result

    def visible_predictions(self, i, *, before_length=False):
        paths = self._paths(i,self.current,self.model)
        return paths if before_length else [p for p in paths if p['length_A']>=self.current['min_length_A']]

    def state(self, cursor=None):
        if self._staging is not None:
            # Publication replaces whole rows. Hand the HTTP writer an immutable
            # snapshot while subsequent fields finish on the coordinator.
            stage = self._staging
            if cursor in self._stage_offsets:
                # A provisional trace and its replacement may arrive between
                # polls. Only send the latest paths for each changed field.
                changed = sorted(set(self._stage_changes[self._stage_offsets[cursor]:]))
                return dict(review_id=self.identity,version=self.version,base_cursor=cursor,
                            poll_cursor=stage['poll_cursor'],progress=stage['progress'].copy(),
                            field_updates=[(i,{k:stage['fields'][i][k] for k in
                                               ('preview_kind','predicted','originals')}) for i in changed])
            return dict(self._staging,fields=self._staging['fields'].copy(),
                        progress=self._staging['progress'].copy())
        cur, config = self.current, self.config
        threshold = cur['threshold']
        floor = cur['min_length_A']
        pending = self.pending
        issue = None
        if ('yolo' in self.methods and not cur.get('start_model')
                and (cur['method']!='yolo' or pending)):
            issue = self.fit.yolo_fit_issue(cur['labels'][0])
        joining = cur['join']['enabled']
        blocked = ([rejected_paths(labels) for labels in cur['labels']]
                   if joining and not cur['join'].get('ignore_rejections') else None)
        tag = self.model['key'], cur['model_id'], threshold, floor, cur['join'], blocked
        if self.cached is None or tag != self.cached[0]:
            predictions, longest = [], floor
            for i in range(len(config['fields'])):
                paths = self.visible_predictions(i,before_length=True)
                longest = max(longest,max((t['length_A'] for t in paths),default=0.))
                predictions.append([t for t in paths if t['length_A']>=floor])
            self.cached = (tag,predictions,longest,*evaluate(predictions,config,threshold))
        _, predictions, longest, summary, metrics = self.cached
        fields = [dict(name=m.get('name') or f"Reference · row {m['row']}",uid=m['uid'],
                       image=f'/filaments/image/{i}.jpg',training=i==0,refs=m.get('refs',[]),
                       predicted=predictions[i],
                       labels=[measured(t,self.fit.psize,config['spacing']) for t in cur['labels'][i]],
                       metrics=metrics[i])
                  for i,m in enumerate(config['fields'])]
        if hasattr(self,'source_fields'):
            for field,metadata in zip(fields,self.source_fields,strict=True):
                field.update(metadata)
                if 'source_index' in field:
                    field['name'] = f"Source index {field['source_index']} · {field['uid']}"
        if joining:
            for f, raw in zip(fields,self.model['predictions'],strict=True):
                f['originals'] = [t for t in raw if t['score']>=threshold]
        return dict(title=config['title'],version=self.version,review_id=self.identity,
                    width=self.shape[1],height=self.shape[0],
                    production=self.production,sample=config.get('sample'),input=config.get('input'),
                    key=self.model['key'],has_references=any(f['refs'] for f in fields),
                    psize=self.fit.psize,diameter=config['diameter'],spacing=config['spacing'],
                    min_length_A=floor,max_length_A=longest,join=cur['join'].copy(),
                    threshold=threshold,round=cur['round'],busy=self.busy,error=self.error,
                    ridge=True,smoothing=True,benchmarks=self.benchmarks,model_id=cur['model_id'],method=cur['method'],methods=self.fit_methods,
                    refit_method=self.refit_method,
                    model_library=self.library.list('filament') if 'yolo' in self.methods else [],
                    start_model=cur.get('start_model'),can_save_model=self.can_save_model,
                    yolo_fit_issue=issue,
                    trained_count=sum(t['kind']=='keep' for t in cur['trained']),
                    can_undo=self.cursor>0,can_redo=self.cursor+1<len(self.history),
                    pending=pending,
                    summary=summary,fields=fields)

    def export(self):
        if self.busy:
            raise ValueError('Wait for the fit to finish')
        state = self.state()
        fields = []
        for f in state['fields']:
            # Resolve replacements first so a short manual correction cannot
            # resurrect the longer model path it superseded.
            traces = [t for t in reviewed(f['predicted'], f['labels'], self.fit.width)
                      if t['length_A']>=state['min_length_A']]
            segments = []
            for t in traces:
                # Scope model row IDs by geometry so refits cannot silently
                # assign an unrelated path the same set of UIDs.
                name = t['id']
                if 'score' in t:
                    name += '-'+hashlib.sha256(np.asarray(t['points'],dtype='<f8').tobytes()).hexdigest()[:16]
                segments.extend(export_rows(dict(t,id=name),uid=f['uid'],shape=self.shape,
                                            psize=self.fit.psize,spacing=state['spacing']))
            fields.append(dict(uid=f['uid'],training=f['training'],labels=f['labels'],
                               traces=traces,segments=segments))
        return dict(version=self.version,round=state['round'],threshold=state['threshold'],
                    min_length_A=state['min_length_A'],join=state['join'],
                    join_recipe=filament_join.RECIPE if state['join']['enabled'] else None,
                    method=state['method'],model_id=state['model_id'],start_model=state['start_model'],
                    centreline_smoothing='curvature-v1' if state['model_id']=='custom' else None,
                    model=self.model['key'],psize=self.fit.psize,shape=self.shape,
                    spacing=state['spacing'],diameter=state['diameter'],fields=fields)

    def check(self, req):
        if self.busy:
            raise ValueError('Wait for the fit to finish')
        if req.get('version')!=self.version:
            raise ValueError('This view has changed. Reload to see the latest version.')

    def field(self, req):
        i = req.get('field')
        if type(i) is not int or not 0<=i<len(self.config['fields']):
            raise ValueError('Unknown micrograph')
        return i

    def points(self, req):
        pts = np.asarray(req['points'], dtype=float)
        if (pts.ndim!=2 or pts.shape[1]!=2 or not 2<=len(pts)<=2048 or not np.isfinite(pts).all()
                or np.any(pts < 0) or np.any(pts > np.asarray(self.shape[::-1])-1)):
            raise ValueError('Choose at least two points inside the image')
        if (np.linalg.norm(pts[0]-pts[-1])<.1*self.fit.width or arc(pts)[-1]>2047*self.fit.step
                or np.any(np.linalg.norm(np.diff(pts,axis=0),axis=1)<1.e-4)):
            raise ValueError('Choose an open path with distinct points')
        return pts

    def ridge_display(self, req):
        """Byte maps for display only. Keep the original float arrays for tracing."""
        self.check(req)
        index = self.field(req)
        r = self.fit.ridge(self.model['key'],index)
        heat = np.where(r.score==-1,0,1+np.rint(np.clip(r.score,0,4)*(254/4)))
        theta = np.rint(r.angle*(256/np.pi)) % 256
        def encoded(a):
            return base64.b64encode(a.astype(np.uint8).tobytes()).decode('ascii')
        return dict(version=self.version,field=index,width=r.score.shape[1],height=r.score.shape[0],
                    scale=r.scale,heat=encoded(heat),angle=encoded(theta))

    def preview(self, req):
        self.check(req)
        i, ends = self.field(req), self.points(req)
        if 'smooth' in req:
            if req['smooth'] is not True or 'bend' in req:
                raise ValueError('Smooth a single existing trace without a new guide.')
            path = smooth_centres(ends,self.fit.width,self.fit.step,self.shape)
            return dict(points=self.points({'points':path}).tolist())
        if len(ends)!=2:
            raise ValueError('Click a start and end')
        bend = req.get('bend')
        if 'bend' in req:
            if (not isinstance(bend,list) or len(bend)!=2 or
                    any(type(x) not in (float,int) for x in bend)):
                raise ValueError('Choose one bend point inside the image.')
            self.points({'points':[ends[0],bend,ends[1]]})
        path = follow(self.fit.ridge(self.model['key'],i), ends, bend=bend)
        path = path.clip(0,np.array(self.shape[::-1])-1)
        if bend is not None:
            path = self.points({'points':path})
        return dict(points=path.tolist())

    def _stage(self, cur, visible, coordinator):
        """Publish only display paths. The reviewed model and journal stay untouched."""
        state = self.state()
        total = len(state['fields'])
        progress = dict(stage='training',field=visible,ready=0,total=total)
        fields = [dict(row,predicted=[],originals=[],metrics=None,preview_kind=None)
                  for row in state['fields']]
        cursor = secrets.token_hex(12)
        self._stage_changes = []
        self._stage_offsets = {cursor:0}
        self._staging = dict(state,fields=fields,busy=True,pending=True,can_save_model=False,
                             progress=progress,error=None,ridge=False,summary=None,poll_cursor=cursor)
        def publish(kind,i,raw,ridge):
            if self._staging is None or self._staging['progress'] is not progress:
                return
            # The temporary key keeps path IDs and joining caches separate.
            model = dict(key=cur['key'] if kind=='full' else 'preview-'+cur['key'],
                         predictions={i:raw})
            paths = self._paths(i,cur,model,ridge=ridge)
            row = dict(fields[i],preview_kind=kind,
                       predicted=[t for t in paths if t['length_A']>=cur['min_length_A']])
            if cur['join']['enabled']:
                row['originals'] = [t for t in raw if t['score']>=cur['threshold']]
            fields[i] = row
            self._stage_changes.append(i)
            cursor = secrets.token_hex(12)
            self._stage_offsets[cursor] = len(self._stage_changes)
            self._staging['poll_cursor'] = cursor
            if kind=='full':
                progress['ready'] += 1
                progress['stage'] = 'scoring'
            else:
                progress['stage'] = 'provisional'
        return lambda *args:coordinator.submit(publish,*args)

    def edit(self, event, trainer, coordinator):
        self.check(event)
        action = event['action']
        cur = deepcopy(self.current)
        if action in ('undo','redo'):
            cursor = self.cursor + (1 if action=='redo' else -1)
            if not 0<=cursor<len(self.history):
                raise ValueError('No further history')
            self.commit(cursor=cursor)
        elif action=='model':
            self.select(cur,event.get('id'))
            self.commit(cur,reload=True)
        elif action=='save_model':
            if not self.can_save_model or event.get('model_id')!=self.model['key']:
                raise ValueError('Refit and review the current filament YOLO model before saving')
            net = network('yolo').restore(io.BytesIO(self.fitted_weights()),device='cpu')
            self.library.save('filament',event.get('name'),net,
                              source=self.config.get('sample') or self.config['title'],
                              input_kind=self.config.get('input','raw'),diameter_A=self.config['diameter'])
        elif action=='rename_model':
            self.library.rename('filament',event.get('model_id'),event.get('name'))
        elif action=='threshold':
            value = float(event['threshold'])
            if not math.isfinite(value) or not 0<=value<=1:
                raise ValueError('Choose a cutoff between zero and one')
            cur['threshold'] = value
            self.commit(cur)
        elif action=='min_length':
            value = minimum_length(event.get('min_length_A'))
            if value!=cur['min_length_A']:
                cur['min_length_A'] = value
                self.commit(cur)
        elif action=='join':
            if cur['method']!='yolo':
                raise ValueError('Fit YOLO before joining filament fragments')
            if not isinstance(event.get('join'),dict):
                raise ValueError('Provide join settings')
            options = filament_join.settings(event['join'])
            if options!=cur['join']:
                cur['join'] = options
                self.commit(cur)
        elif action in ('label','remove'):
            previous = self.current
            self.label(cur,event)
            self.commit(cur)
            if event.get('compact') is True:
                # Edits affect only one field. A rejection can change which
                # fragments are joined, but never the source or reference.
                state = self.state()
                i = event['field']
                row = state.pop('fields')[i]
                update = dict(labels=row['labels'])
                if (cur['join']['enabled'] and not cur['join'].get('ignore_rejections')
                        and rejected_paths(previous['labels'][i])!=rejected_paths(cur['labels'][i])):
                    update.update(predicted=row['predicted'],metrics=row['metrics'])
                return dict(state,base_version=event['version'],field_updates=[(i,update)])
        elif action in ('start_model','clear_training','refit'):
            parent = None
            # Keep numerical settings in the journal so undo and reopening
            # always resolve the actual reviewed fit, even after a restart.
            for k in (*FIT_FLAGS,*FIT_DIGESTS):
                cur.pop(k,None)
            if action=='start_model':
                if 'yolo' not in self.fit_methods or 'model_id' not in event:
                    raise ValueError('Choose a filament YOLO starting model')
                selected = event['model_id']
                if selected is not None:
                    self.library.get('filament',selected)
                if selected==cur.get('start_model'):
                    return self.state()
                cur.update(start_model=selected,trained=[],round=0,method='yolo' if selected else 'filter')
                if selected is None:
                    cur['join'] = filament_join.settings()
            elif action=='clear_training':
                prior = next((name for name,b in self.presets.items() if b['n']==0),None)
                if prior is not None:
                    self.select(cur,prior)
                    self.commit(cur,reload=True)
                    return self.state()
                cur['labels'][0] = []
                cur.update(trained=[], round=0, method='filter',threshold=DEFAULT_THRESHOLD,start_model=None,
                           join=filament_join.settings())
            else:
                method = event.get('method',self.refit_method)
                if method not in self.fit_methods:
                    if 'yolo' in self.fit_methods:
                        raise ValueError('Choose YOLO for new filament fits. Earlier models are for comparison only.')
                    raise ValueError('Unavailable filament fitting method')
                labels = cur['labels'][0]
                if not any(t['kind']=='keep' for t in labels):
                    raise ValueError('Accept one training trace first')
                if method==cur['method'] and not self.pending:
                    raise ValueError('No pending training edits')
                if method=='yolo':
                    engine = network(method)
                    if engine.fused_training(self.fit.device):
                        cur['fused'] = True
                    if (os.environ.get('LIVE_PICKER_TWO_STAGE')!='0' and cur['method']=='yolo'
                            and engine.can_update(cur['trained'],labels,provisional=True)):
                        parent = dict(key=self.model['key'],sha256=self.model['weights_sha256'],
                                      count=len(cur['trained']))
                cur.update(trained=deepcopy(labels), round=cur['round']+1,method=method)
            if cur['method']=='yolo' and network('yolo').mixed_inference(self.fit.device):
                cur['mixed'] = True
            options = fit_options(cur)
            cur.update(model_id='custom',key=self.fit.key(cur['trained'],**options))
            if cur.get('damaged_key')==cur['key']:
                options['damaged_key'] = cur.pop('damaged_key')
            if action=='refit' and cur['method']=='yolo':
                visible = self.field(event) if 'field' in event else 0
                options.update(visible=visible,parent=parent,on_field=self._stage(cur,visible,coordinator))
            self.busy, self.error = True, None
            def finish(future):
                try:
                    self.commit(cur,model=future.result())
                except Exception as exc:
                    self.error = str(exc)
                finally:
                    self._staging = None
                    self.busy = False
            try:
                future = trainer.submit(self.fit.fit,cur['trained'],**options)
            except Exception:
                self._staging = None
                self.busy = False
                raise
            future.add_done_callback(lambda f:coordinator.submit(finish,f))
        else:
            raise ValueError('Unknown filament action')
        return self.state()

    def label(self, cur, event):
        i = self.field(event)
        labels = cur['labels'][i]
        uid = event.get('id')
        index = next((j for j,t in enumerate(labels) if t['id']==uid),None)
        if index is None and (uid is not None or event['action']=='remove'):
            raise ValueError('Select an existing label')
        if event['action']=='remove':
            labels.pop(index)
            return
        if event['kind'] not in ('keep','junk'):
            raise ValueError('Choose keep or junk')
        pts = self.points(event)
        # Keep exact reference and proposal centres, including their endpoints.
        # A new freehand path gets a uniform arc-length grid for training/export.
        original = event['points']
        sources = self.config['fields'][i].get('refs',[])+self.visible_predictions(i)
        candidates = sources+labels
        if not any(t['points']==original for t in candidates):
            pts = resample(pts,self.fit.step)
        new = dict(id=uid or secrets.token_hex(10),points=pts.tolist(),kind=event['kind'])
        segment_rows(new,uid=self.config['fields'][i]['uid'],shape=self.shape,
                     psize=self.fit.psize,spacing=self.config['spacing'])
        if index is not None:
            prev = labels[index]
            if 'replaced' in prev or prev['points']!=new['points']:
                new['replaced'] = prev.get('replaced',prev['points'])
            labels[index] = new
        else:
            if 'original' in event:
                source = next((t for t in sources if t['id']==event['original']), None)
                if source is None:
                    raise ValueError('The original trace is unavailable')
                if source['points']!=new['points']:
                    new['replaced'] = source['points']
            if any(t['points']==new['points'] for t in labels):
                raise ValueError('Already reviewed')
            labels.append(new)
