# SPDX-License-Identifier: AGPL-3.0-only
"""Shared training annotations for independent teaching engines.

All positions are image pixels from the upper left corner. A draft rectangle
is display-only. Completed rectangles supervise only the U-Net when enabled.
The journal contains explicit human actions and no model suggestions.
"""
from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
from queue import Empty, Queue
import secrets
from threading import Event, Lock
from time import perf_counter

import numpy as np
from scipy.ndimage import maximum_filter
import gpu_scheduler
from teach_display import Display, default_filters
from teach_species import conflicts, diameter_px, species_id, validate_species
from model_library import ModelLibrary

ROOT = Path(__file__).resolve().parent
STUDIES = {}
NCC_CUTOFF = {}
UNET_CUTOFF = {}
FILTERED_CUTOFF = {}
STROKE_TEMPLATES = 12


def number(v, minimum, maximum, *, inclusive=False):
    if (type(v) not in (int,float) or not math.isfinite(v) or v<minimum
            or (v>maximum if inclusive else v>=maximum)):
        raise ValueError('Position outside the image')
    return float(v)


def index(v,items):
    if type(v) is not int or not 0<=v<len(items):
        raise ValueError('Unknown annotation')
    return v


def mask_on_grid(a, pitch, pixel, shape):
    """Only project mask cells with native support. Never extrapolate edge labels."""
    if a.dtype!=np.bool_ or a.ndim!=2 or pitch<=0:
        raise ValueError('Invalid junk mask')
    y,x = [np.floor((np.arange(n)+.5)*pixel/pitch).astype(int) for n in shape]
    out = np.zeros(shape,dtype=bool)
    y,x = y[y<a.shape[0]],x[x<a.shape[1]]
    out[:len(y),:len(x)] = a[np.ix_(y,x)]
    return out


@dataclass
class Source:
    name: str
    title: str
    pixel: float
    diameter: float
    fields: dict
    examples: list
    identity: str
    path: Path
    read: object
    preview: object
    mask: object
    default_input: str = 'denoised'
    alternate: object = None
    diameter_origin: str = 'Sample setup'
    pretrained_id: str | None = None

    @property
    def sources(self):
        return ['raw','denoised'] if self.alternate else [self.default_input]

    def plane(self,i,kind):
        if kind not in self.sources or i not in self.fields:
            raise ValueError('Unavailable image or source')
        a = (self.read if kind==self.default_input else self.alternate)(i)
        meta = self.fields[i]
        if (a.shape!=(meta['height'],meta['width']) or a.dtype!=np.float32
                or not np.isfinite(a).all()):
            raise ValueError('Image geometry or pixel values changed')
        return a


def hub_source(sample):
    from sample_model import local_plane
    fields = {i:dict(id=i,title=('Training' if i in sample.training_fields else 'Test')+f' {i+1}',
                     width=row['shape'][1],height=row['shape'][0],uid=row['uid'],
                     training=i in sample.training_fields) for i,row in enumerate(sample.rows)}
    # Older exports have no source order. Neither the sample ID nor the
    # local stack position can recover it after subsetting.
    for i,row in enumerate(sample.rows):
        if row.get('file'):
            fields[i]['filename'] = Path(row['file']).name
        for key in ('df1_A','df2_A'):
            if key in row:
                fields[i][key] = row[key]
        for key in ('source_index','inspect_index'):
            if type(row.get(key)) is int and row[key]>=0:
                fields[i][key] = row[key]
    name = sample.real.name
    input_key = 'denoised' if sample.denoised is not None else 'raw'
    examples = []
    if sample.config.get('seed'):
        examples = [dict(field=0,x=float(p['x'])+.5,y=float(p['y'])+.5,kind='positive')
                    for p in sample.refs[0]]
    def load(i,key):
        return local_plane(sample.data,sample.rows[i],key)
    alt = 'raw' if input_key=='denoised' else 'denoised'
    other = (lambda i:load(i,alt)) if all(r.get(alt) for r in sample.rows) else None
    return Source(name, f"{name} · {sample.manifest['project']} / {sample.manifest['job']}",
                  float(sample.psize),float(sample.diameter/sample.psize),fields,examples,
                  sample.identity[1],sample.real/'teach.json',lambda i:load(i,input_key),
                  None,lambda i:load(i,'mask') if sample.rows[i].get('mask') else None,
                  input_key,other,pretrained_id=(getattr(sample,"pretraining",None) or {}).get("model_id"))


def peaks(heat, diameter):
    """Fixed physical spacing and subpixel peak positions for dense maps."""
    if heat.ndim!=2 or not np.isfinite(heat).all():
        raise ValueError('Invalid dense response')
    if np.ptp(heat)==0:
        return []
    local = maximum_filter(heat,size=2*max(1,round(.22*diameter))+1,mode='nearest')
    y,x = np.where((heat>0)&(heat==local))
    if not len(x):
        return []
    values = heat[y,x]
    h,w = heat.shape
    def refine(a,b):
        return np.clip(.5*(b-a)/np.maximum(2*values-a-b,1e-9),-.5,.5)
    dx = refine(heat[y,(x-1).clip(0)],heat[y,(x+1).clip(max=w-1)])
    dy = refine(heat[(y-1).clip(0),x],heat[(y+1).clip(max=h-1),x])
    # Keep edge pixels at their centres if no quadratic fit is available.
    dx[(x==0)|(x==w-1)] = 0
    dy[(y==0)|(y==h-1)] = 0
    step = .60*diameter
    bins, result = {}, []
    for i in np.argsort(-values,kind='stable'):
        px,py = float(x[i]+.5+dx[i]),float(y[i]+.5+dy[i])
        cell = int(px//step),int(py//step)
        if any((px-xx)**2+(py-yy)**2<step**2
               for u in range(cell[0]-1,cell[0]+2) for v in range(cell[1]-1,cell[1]+2)
               for xx,yy in bins.get((u,v),())):
            continue
        bins.setdefault(cell,[]).append((px,py))
        result.append(dict(x=px,y=py,score=float(values[i])))
    return result


def inside(region,mark):
    return (mark['field']==region['field'] and region['x0']<=mark['x']<region['x1']
            and region['y0']<=mark['y']<region['y1'])


def stroke_templates(strokes,marks,diameter):
    """Sample a bounded set of rejection templates along the painted paths.

    Give each selected stroke a turn before taking another point from the
    same stroke. Avoid dense clusters, explicit negatives and positive centres.
    """
    if not strokes:
        return []
    paths = []
    limit = STROKE_TEMPLATES
    for i in np.linspace(0,len(strokes)-1,min(len(strokes),limit),dtype=int):
        s = strokes[i]
        points = np.asarray(s['points'],float)
        length = np.r_[0.,np.hypot(*np.diff(points,axis=0).T).cumsum()]
        # Probe the middle, both ends, then successively finer intervals so
        # the budget cannot be consumed entirely at the beginning of a path.
        fractions = [.5,0.,1.]
        for n in (4,8,16,32):
            fractions.extend(np.arange(1,n,2)/n)
        u = np.asarray(fractions)*length[-1]
        xy = np.column_stack([np.interp(u,length,z) for z in points.T])
        paths.append((s['field'],xy))
    result = []
    for j in range(max(len(xy) for _,xy in paths)):
        for field,xy in paths:
            if j>=len(xy):
                continue
            x,y = map(float,xy[j])
            if any(m['field']==field and (x-m['x'])**2+(y-m['y'])**2<=(.5*diameter)**2
                   for m in marks):
                continue
            if any(m['field']==field and (x-m['x'])**2+(y-m['y'])**2<(.75*diameter)**2
                   for m in result):
                continue
            result.append(dict(field=field,x=x,y=y,kind='negative'))
            if len(result)==limit:
                return result
    return result


@dataclass(frozen=True)
class _ReviewSnapshot:
    """Identity of one completed revision in the bounded score cache."""
    version: int
    model_input: str
    diameter: float
    labels: str
    model_id: str


@dataclass(frozen=True)
class _YoloTask:
    """One immutable revision. A worker must never read the live journal."""
    worker: object
    key: tuple
    version: int
    start: float
    images: dict
    marks: list
    strokes: list
    masks: dict
    start_model: str | None = None
    library: object = None
    light: bool = False
    calibration_source: tuple | None = None
    ranking: str = 'yolo'
    provisional: bool = False
    cancel: Event | None = None

    def run(self,progress=None):
        _,_,field,diameter,_ = self.key
        options = dict(strokes=self.strokes)
        if progress is not None:
            options['progress']=progress
        if self.cancel is not None:
            if self.cancel.is_set():
                raise ValueError('YOLO preview superseded. Score the current annotations again.')
            options.update(cancel=self.cancel,provisional=self.provisional)
        if self.ranking=='combined':
            options['ranking']=self.ranking
        if self.masks:
            options['masks'] = self.masks
        if self.start_model:
            options.update(start_model=self.start_model,library=self.library)
            if self.light:
                options["light"] = True
            if self.calibration_source:
                options['calibration_source'] = self.calibration_source
        with gpu_scheduler.slot(trim=True,device=getattr(self.worker,'device',None)):
            return self.worker.score(self.images,self.marks,field,diameter,**options)


class TeachingSession:
    def __init__(self,source,device='cpu',*,library=None):
        # Keep the import grid, sample identity and initial size stable. Only
        # this session's scale changes. Coordinates stay in the original grid.
        self.source,self.device = replace(source),device
        self.library = library or ModelLibrary(source.path.parent/'.models')
        self.start_model = None
        # An empty schema denotes the original single-particle detector.
        # Existing journal entries implicitly belong to the first species.
        self.species = []
        self.initial_diameter = source.diameter
        short_side = min(min(f['height'],f['width']) for f in source.fields.values())
        self.min_diameter_A = min(8.,source.diameter)*source.pixel
        self.max_diameter_A = max(.5*short_side,source.diameter)*source.pixel
        self.marks,self.regions,self.strokes = [],[],[]
        self.use_regions = True
        self.events,self.cursor,self.version = [],0,secrets.randbits(42)
        self.engines,self.images,self.masks = {},OrderedDict(),{}
        self.model_input = source.default_input
        self.pu_count = None
        self.preview_unet = None
        self.preview_template = None
        self.preview_yolo = None
        self.neural_engine = None
        # Keep the quick preview and both checkpoints while a grouped edit
        # from any of those overlays may still be in flight.
        self.proposals = deque(maxlen=3)
        self.cancel_fit = Event()
        # The last scored revision may still supply coordinates for paused
        # review. It never authorizes a production run after labels change.
        self.review_snapshot = None
        self.pending_import = None
        self.active_engine = None
        self.display = Display(self.source)
        self.similarity = None
        self.scores = OrderedDict()
        if source.path.exists():
            data = json.loads(source.path.read_text())
            if data['identity']!=source.identity:
                raise ValueError('Teaching annotations belong to a different sample')
            self.events,self.cursor,self.version = data['events'],data['cursor'],data['version']
            if not 0<=self.cursor<=len(self.events):
                raise ValueError('Invalid teaching history')
            self.replay()

    def field(self,i,training=False):
        if type(i) is not int or i not in self.source.fields:
            raise ValueError('Unknown image')
        row = self.source.fields[i]
        if training and not row['training']:
            raise ValueError('Test micrographs cannot supply training annotations')
        return row

    def check(self,request):
        if request['sample']!=self.source.name or request['version']!=self.version:
            raise ValueError('This sample changed. Reload it to see the current annotations.')

    def unused(self):
        if self.species:
            return []
        return [e for e in self.source.examples if self.near(e) is None]

    def state(self):
        import teach_yolo
        available,reason = teach_yolo.availability(self.device,start_model=self.start_model)
        s = self.source
        unused = self.unused()
        diameter_A = s.diameter*s.pixel
        # Test views may reverse a size change without undoing a label edit.
        def diameter_species(index):
            if 0 <= index < len(self.events) and self.events[index]['op']=='diameter':
                return self.events[index].get('species',0)
            return None

        title = s.title
        if s.diameter_origin=='Folder setup':
            title = f"{title.rsplit(' · ',1)[0]} · {diameter_A:g} Å"
        return dict(sample=s.name,title=title,diameter=s.diameter,pixel=s.pixel,
                    diameter_A=diameter_A,initialDiameter_A=self.initial_diameter*s.pixel,
                    minDiameter_A=self.min_diameter_A,maxDiameter_A=self.max_diameter_A,
                    diameterOrigin=s.diameter_origin,
                    sources=s.sources,input=s.default_input,defaultLowpass=default_filters(s),
                    pu_supported=True,pu_count=self.pu_count,
                    yolo_available=available,yolo_reason=reason,
                    species=deepcopy(self.species),
                    model_library=[] if self.species else self.library.list('particle'),start_model=self.start_model,
                    pretrained_id=None if self.species else self.source.pretrained_id,
                    can_save_model=bool(not self.species and self.preview_yolo and self.preview_yolo['positives']
                                        and self.active_engine=='C'),
                    version=self.version,fields=list(s.fields.values()),
                    thresholds=dict(A=NCC_CUTOFF.get(s.name,.55),B=UNET_CUTOFF.get(s.name,.60),
                                    C=teach_yolo.DEFAULT_THRESHOLD,filtered=FILTERED_CUTOFF.get(s.name,.40)),
                    marks=self.marks.copy(),regions=self.regions.copy(),strokes=self.strokes.copy(),
                    useRegions=self.use_regions,
                    undoDiameterSpecies=diameter_species(self.cursor-1),
                    redoDiameterSpecies=diameter_species(self.cursor),
                    canUndo=self.cursor>0,
                    canRedo=self.cursor<len(self.events),examples=len(unused),
                    exampleField=unused[0]['field'] if unused else None)

    def near(self,p):
        k = p.get('species',0)
        dist,ix = min((((p['x']-m['x'])**2+(p['y']-m['y'])**2,i)
                       for i,m in enumerate(self.marks) if m['field']==p['field']
                       and m.get('species',0)==k),
                      default=(math.inf,None))
        return ix if dist<(.20*diameter_px(self,k))**2 else None

    def _schema(self,value):
        species = validate_species(value,self.min_diameter_A,self.max_diameter_A)
        retained = max(1,len(species))
        if any(m.get('species',0)>=retained for m in self.marks+self.strokes):
            raise ValueError('Clear labels for the removed species first. The first species is retained.')
        # A rename must not silently swap two existing output channels.
        old = {s['name'].casefold():i for i,s in enumerate(self.species)}
        if any(old.get(s['name'].casefold(),i)!=i for i,s in enumerate(species)):
            raise ValueError('Keep species in their original order when renaming them.')
        return species

    def command(self,e):
        op = e['op']
        if op=='species':
            return dict(op=op,species=self._schema(e.get('species')))
        if op in ('add','stroke','remove','diameter','reset','relabel'):
            k = species_id(self.species,e)
            tag = dict(species=k) if self.species else {}
        if self.species and op in ('start_model','region','finish','reopen','delete','use_regions','examples'):
            raise ValueError('This action is only available in single-species mode.')
        if op=='start_model':
            model_id = e['model_id']
            if model_id is not None:
                self.library.get('particle',model_id)
            return dict(op=op,model_id=model_id)
        if op in ('accept','reject'):
            return self.review_suggestions(e)
        if op=='import':
            from teach_pick_review import selection
            return selection(self,e)
        if op=='stroke':
            row = self.field(e.get('field'),True)
            radius = e.get('radius')
            points = e.get('points')
            if type(radius) not in (float,int) or not 0<radius<=diameter_px(self,k):
                raise ValueError('Use a brush radius up to one particle diameter')
            if (not isinstance(points,list) or not 2<=len(points)<=4096
                    or any(not isinstance(p,list) or len(p)!=2 for p in points)):
                raise ValueError('Draw a brush path with 2 to 4096 points')
            points = [[number(x,0,row['width']),number(y,0,row['height'])] for x,y in points]
            return dict(op=op,item=dict(field=e['field'],points=points,radius=float(radius),**tag))
        if op=='use_regions':
            self.field(e.get('field'),True)
            if type(e.get('enabled')) is not bool:
                raise ValueError('Expected a boolean region training option')
            return dict(op=op,field=e['field'],enabled=e['enabled'])
        if op=='diameter':
            # The field supplies the ruler. Only the sample/species size is saved.
            self.field(e.get('field'))
            size = e.get('diameter_A')
            if (type(size) not in (float,int) or
                    not self.min_diameter_A<=size<=self.max_diameter_A):
                raise ValueError(f'Enter a diameter from {self.min_diameter_A:g} to '
                                 f'{self.max_diameter_A:g} Å for this image grid')
            if math.isclose(size,diameter_px(self,k)*self.source.pixel,rel_tol=1e-12):
                raise ValueError('The selected diameter is already in use')
            return dict(op=op,diameter_A=float(size),**tag)
        if op=='examples':
            candidates = self.unused()
            if not candidates:
                raise ValueError('All available examples are already marked')
            e = dict(op='add',**candidates[0])
            k,tag = 0,{}
            op = 'add'
        if op=='add':
            row = self.field(e['field'],True)
            if e['kind'] not in ('positive','negative'):
                raise ValueError('Expected a positive or a rejection')
            p = dict(field=e['field'],x=number(e['x'],0,row['width']),
                     y=number(e['y'],0,row['height']),kind=e['kind'],**tag)
            if p['kind']=='positive' and conflicts(self,k,p['field'],p['x'],p['y']):
                raise ValueError('Another species is already labelled at that centre.')
            near = self.near(p)
            if near is not None and e.get('index') is None and self.marks[near]['kind']!=p['kind']:
                raise ValueError('Select the existing mark to change its label.')
            idx = index(e['index'],self.marks) if e.get('index') is not None else near
            if idx is not None and self.marks[idx].get('species',0)!=k:
                raise ValueError('Select the species that owns this label.')
            if idx is not None and self.marks[idx]['field']!=p['field']:
                raise ValueError('Move a mark on its original micrograph')
            if idx is not None and near is not None and near!=idx:
                raise ValueError('Another mark already occupies that position')
            if idx is not None and 'origin' in self.marks[idx]:
                p['origin'] = self.marks[idx]['origin']
            return dict(op=op,index=idx,item=p)
        if op=='region':
            row = self.field(e['field'],True)
            idx = index(e['index'],self.regions) if e.get('index') is not None else None
            if idx is not None and (self.regions[idx]['complete'] or self.regions[idx]['field']!=e['field']):
                raise ValueError('Reopen this rectangle on its original micrograph first')
            a = dict(field=e['field'],complete=False)
            for axis,dim in [('x','width'),('y','height')]:
                lo,hi = sorted(number(e[axis+i],0,row[dim],inclusive=True) for i in ('0','1'))
                if hi-lo<1:
                    raise ValueError('Draw a rectangle with nonzero width and height')
                a[axis+'0'],a[axis+'1'] = lo,hi
            return dict(op=op,index=idx,item=a)
        if op in ('remove','relabel'):
            idx = index(e['index'],self.marks)
            old = self.marks[idx]
            if old.get('species',0)!=k:
                raise ValueError('Select the species that owns this label.')
            if op=='remove':
                return dict(op=op,index=idx)
            target = species_id(self.species,dict(species=e.get('target')))
            item = dict(old,species=target)
            if old['kind']!='positive' or target==k or self.near(item) is not None:
                raise ValueError('Choose another species with no label at this centre.')
            return dict(op='add',index=idx,item=item)
        if op in ('finish','reopen','delete'):
            idx = index(e['index'],self.regions)
            if op!='delete' and self.regions[idx]['complete']==(op=='finish'):
                raise ValueError('This region already has that status')
            return dict(op=op,index=idx)
        if op=='reset':
            return dict(op=op,**tag)
        raise ValueError('Unknown teaching action')

    def apply(self,action):
        op,j = action['op'],action.get('index')
        if op=='species':
            self.species = self._schema(action['species'])
            if self.species:
                self.source.diameter = diameter_px(self,0)
                self.start_model = None
            else:
                # Preserve old single-species hashes and library compatibility.
                self.marks = [{k:v for k,v in m.items() if k!='species'} for m in self.marks]
                self.strokes = [{k:v for k,v in s.items() if k!='species'} for s in self.strokes]
            return
        if op=='start_model':
            self.start_model = action['model_id']
            return
        if op in ('import','reject'):
            from teach_pick_review import replay
            replay(self,action['items'],kind='negative' if op=='reject' else 'positive')
            return
        if op=='stroke':
            self.strokes.append(action['item'])
            return
        if op=='use_regions':
            self.use_regions = action['enabled']
            return
        if op=='diameter':
            size = action['diameter_A']
            if not self.min_diameter_A<=size<=self.max_diameter_A:
                raise ValueError('Saved particle diameter is outside this image grid')
            if self.species:
                k = species_id(self.species,action)
                self.species[k] = dict(self.species[k],diameter_A=size)
                self.source.diameter = diameter_px(self,0)
            else:
                self.source.diameter = size/self.source.pixel
            return
        if op=='reset':
            if self.species:
                k = species_id(self.species,action)
                self.marks = [m for m in self.marks if m.get('species',0)!=k]
                self.strokes = [s for s in self.strokes if s.get('species',0)!=k]
                if k==0:
                    self.regions = []
                return
            self.marks,self.regions,self.strokes = [],[],[]
            self.use_regions = True
            return
        if op in ('add','remove') and j is not None:
            old,new = self.marks[j],action.get('item')
            if old['kind']=='positive':
                for i,a in enumerate(self.regions):
                    if (a['complete'] and inside(a,old)
                            and (not new or new['kind']!='positive' or not inside(a,new))):
                        self.regions[i] = dict(a,complete=False)
        if op in ('add','region'):
            items = self.marks if op=='add' else self.regions
            if j is None:
                items.append(action['item'])
            else:
                items[j] = action['item']
        elif op in ('remove','delete'):
            (self.marks if op=='remove' else self.regions).pop(j)
        elif op in ('finish','reopen'):
            self.regions[j] = dict(self.regions[j],complete=op=='finish')
        else:
            raise ValueError('Invalid journal entry')

    def replay(self):
        self.marks,self.regions,self.strokes = [],[],[]
        self.species = []
        self.start_model = None
        self.use_regions = True
        self.source.diameter = self.initial_diameter
        for e in self.events[:self.cursor]:
            self.apply(e)

    def edit(self,e):
        self.check(e)
        if self.species and e['op'] in ('save_model','rename_model'):
            raise ValueError('The saved model library supports single-species detectors only.')
        if e['op']=='save_model':
            from yolo_production import reviewed_model
            if self.active_engine!='C' or not self.preview_yolo or not self.preview_yolo['positives']:
                raise ValueError('Add a centre and preview the current YOLO fit before saving.')
            net,meta = reviewed_model(self,version=e['version'],input_kind=e.get('input'),
                                      model_id=e.get('model_id'))
            self.library.save('particle',e.get('name'),net,source=self.source.name,
                              input_kind=meta['input'],diameter_A=meta['diameter'])
            return self.state()
        if e['op']=='rename_model':
            self.library.rename('particle',e.get('model_id'),e.get('name'))
            return self.state()
        previous_start = self.start_model
        previous_species = self.species.copy()
        previous = self.events,self.cursor,self.version
        try:
            if e['op'] in ('undo','redo'):
                self.cursor += 1 if e['op']=='redo' else -1
                if not 0<=self.cursor<=len(self.events):
                    raise ValueError('No more actions in this direction')
                self.replay()
            else:
                a = self.command(e)
                self.apply(a)
                self.events = self.events[:self.cursor]+[a]
                self.cursor += 1
            self.version += 1
            data = dict(identity=self.source.identity,events=self.events,
                        cursor=self.cursor,version=self.version)
            path = self.source.path
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
            tmp.replace(path)
            self.cancel_fit.set()
            self.cancel_fit = Event()
            self.pending_import = None
            self.preview_unet = None
            self.preview_template = None
            self.preview_yolo = None
            if self.neural_engine:
                self.neural_engine.invalidate()
            if previous_species!=self.species:
                # Do not reuse a worker or paused overlay across channel changes.
                self.engines.pop('C',None)
                self.review_snapshot = None
                self.proposals.clear()
            if (previous_start!=self.start_model or e['op']=='reset'
                    or (not self.start_model and not any(m['kind']=='positive' for m in self.marks))
                    or (self.review_snapshot and self.review_snapshot.diameter!=self.source.diameter)):
                self.review_snapshot = None
                self.proposals.clear()
            if self.proposals and self.proposals[-1]['diameter']!=self.source.diameter:
                self.proposals.clear()
        except Exception:
            self.events,self.cursor,self.version = previous
            self.replay()
            raise
        # Return the exact journal action only after the atomic save. A click
        # shouldn't rescan the model library or resend every field and label.
        if e.get('delta') is True and e['op'] in ('add','remove','stroke','accept','reject'):
            unused = self.unused()
            return dict(sample=self.source.name,version=self.version,delta=a,
                        canUndo=True,canRedo=False,can_save_model=False,
                        undoDiameterSpecies=None,redoDiameterSpecies=None,
                        examples=len(unused),exampleField=unused[0]['field'] if unused else None,
                        regions=self.regions.copy())
        return self.state()


    def active_regions(self,engine):
        if engine!='B' or not self.use_regions:
            return []
        return [a for a in self.regions if a['complete']]

    def label_digest(self,engine):
        labels = [self.marks,self.active_regions(engine),self.strokes]
        if self.species:
            labels.append(self.species)
        if engine=='C' and self.start_model:
            labels.append(self.start_model)
        return sha256(json.dumps(labels,sort_keys=True).encode()).hexdigest()

    @property
    def unet_key(self):
        # Keep an injected all-field preview under B when trying a PU fit.
        return 'B' if self.pu_count is None else ('B',self.pu_count)

    def inputs(self,field,engine):
        """Return the labelled training fields and one inference field, loaded lazily."""
        self.field(field)
        complete = self.active_regions(engine)
        train = {a['field'] for a in self.marks+complete+self.strokes}
        for i in train:
            self.field(i,True)
        for i in sorted(train|{field}):
            if i not in self.images:
                self.images[i] = self.source.plane(i,self.model_input)
            self.images.move_to_end(i)
        if engine in ('B','C') and self.source.mask is not None:
            # The inference field may itself have an annotation on disk.
            # Only fields that supplied labels to this engine can teach it.
            for i in sorted(train):
                if i not in self.masks:
                    self.masks[i] = self.source.mask(i)
        for i in list(self.images):
            if len(self.images)<=len(train)+4:
                break
            if i not in train and i!=field:
                del self.images[i]
        masks = {k:self.masks[k] for k in train if self.masks.get(k) is not None}
        return self.images,complete,masks

    def select_engine(self,req):
        """Validate a request before it can replace any preview or input."""
        self.check(req)
        engine,field = req['engine'],req['field']
        ranking=req.get('ranking','yolo')
        if self.species and (engine!='C' or ranking!='yolo'):
            raise ValueError('Multispecies samples use joint YOLO detector scores.')
        if ranking not in ('yolo','combined') or (engine!='C' and 'ranking' in req):
            raise ValueError('Choose YOLO only or combined scoring for single particles.')
        if engine not in ('A','B','C'):
            raise ValueError('Choose Templates, U-Net or YOLO')
        if type(req.get('highpass',False)) is not bool:
            raise ValueError('Expected a boolean background option')
        highpass = engine=='A' and req.get('highpass',False)
        count = req.get('pu_count')
        if count is not None and (engine!='B' or type(count) is not int or not 1<=count<=10000):
            raise ValueError('For U-Net PU training, enter an integer from 1 to 10,000 particles per image.')
        kind = req.get('input',self.source.default_input)
        if kind not in self.source.sources:
            raise ValueError('Unavailable model input')
        self.field(field)
        if not (engine=='C' and self.start_model) and not any(m['kind']=='positive' for m in self.marks):
            raise ValueError('Mark a particle centre on a training image first')
        if engine=='C':
            import teach_yolo
            if req.get('highpass'):
                raise ValueError('The background filter applies only to templates.')
            available,reason = teach_yolo.availability(self.device,start_model=self.start_model)
            if not available:
                raise ValueError(reason or 'YOLO is unavailable on this server.')
        if kind!=self.model_input:
            self.engines.clear()
            self.images.clear()
            self.model_input = kind
            self.cancel_fit.set()
            self.cancel_fit = Event()
            self.review_snapshot = None
            self.proposals.clear()
            self.preview_unet = self.preview_template = self.preview_yolo = None
            if self.neural_engine:
                self.neural_engine.invalidate()
        self.active_engine = engine
        return kind,engine,field,highpass,count,ranking

    def score(self,req):
        """Synchronous local entry point. HTTP uses TeachingRoom.http_score."""
        result = self.prepare_score(self.select_engine(req),provisional=req.get('provisional') is True)
        if isinstance(result,_YoloTask):
            return self.finish_yolo(result,result.run())
        return result

    def prepare_score(self,selection,*,provisional=False):
        kind,engine,field,highpass,count,ranking = selection
        start = perf_counter()
        labels = self.label_digest(engine)
        if engine=='C':
            result = self.prepare_yolo((kind,'C',field,self.source.diameter,labels),start,ranking)
            if isinstance(result,_YoloTask) and getattr(result.worker,'two_stage',False):
                return replace(result,provisional=provisional,cancel=self.cancel_fit)
            return result
        if engine=='B' and count!=self.pu_count:
            # Bound GPU memory to one active PU count plus the regular B model.
            if self.pu_count is not None:
                self.engines.pop(self.unet_key,None)
            self.pu_count = count
            self.preview_unet = None
        scorer = self.unet_key if engine=='B' else ('A-filtered' if highpass else 'A')
        key = kind,scorer,field,self.source.diameter,labels
        if engine=='A' and key in self.scores and (scorer not in self.engines or
                any(m['field'] not in self.images for m in self.marks+self.strokes)):
            # A peak list alone cannot supply source crops for a frozen run.
            del self.scores[key]
        if engine=='B' and key in self.scores:
            # A cached overlay alone is insufficient for launching this revision.
            from teach_production import has_weights
            if not has_weights(self,self.scores[key][1].get('model_id')):
                del self.scores[key]
        if key in self.scores:
            self.scores.move_to_end(key)
            peaks_out, info = self.scores[key]
            info = dict(info,cached=True,new_steps=0)
        else:
            a,complete,masks = self.inputs(field,engine)
            if scorer not in self.engines:
                if engine=='A':
                    from teach_templates import TemplateEngine
                    self.engines[scorer] = TemplateEngine(self.device,highpass=highpass)
                elif count is not None:
                    from teach_pu import PUEngine
                    self.engines[scorer] = PUEngine(self.device,count)
                else:
                    from teach_unet import UNetEngine
                    self.engines['B'] = UNetEngine(self.device)
            worker = self.engines[scorer]
            begin = perf_counter()
            if engine=='A':
                from template_production import identity
                sampled = stroke_templates(self.strokes,self.marks,self.source.diameter)
                scores = worker.score(a,self.marks+sampled,field,self.source.diameter)
                positive = sum(m['kind']=='positive' for m in self.marks)
                info = dict(positives=positive,negatives=len(self.marks)-positive,angles=worker.angles,
                            fields=len({m['field'] for m in self.marks+sampled}),
                            model_id=identity(self.source,kind,labels,worker),
                            highpass=highpass,strokes=len(self.strokes),stroke_templates=len(sampled))
            else:
                scores = worker.score(a,self.marks,complete,masks,field,self.source.diameter,
                                      strokes=self.strokes)
                info = worker.info.copy()
            info.update(cached=False,map_ms=(perf_counter()-begin)*1000,
                        diameter_A=self.source.diameter*self.source.pixel)
            if scores.shape!=a[field].shape:
                raise ValueError('Model response differs from the image geometry')
            peaks_out = peaks(scores,self.source.diameter)
            self.scores[key] = (peaks_out,info)
            while len(self.scores)>24:
                self.scores.popitem(last=False)
        if engine=='B':
            self.preview_unet = dict(version=self.version,input=kind,diameter=info['diameter_A'],
                pu_count=self.pu_count,
                default_threshold=UNET_CUTOFF.get(self.source.name,.60),
                **{k:info[k] for k in ('model_id','positives','negatives','strokes','fields')})
        else:
            self.preview_template = dict(version=self.version,input=kind,diameter=info['diameter_A'],
                default_threshold=FILTERED_CUTOFF.get(self.source.name,.40) if highpass else NCC_CUTOFF.get(self.source.name,.55),
                **{k:info[k] for k in ('model_id','positives','negatives','strokes','fields',
                                       'stroke_templates','highpass','angles')})
        return dict(sample=self.source.name,engine=engine,input=kind,version=self.version,field=field,
                    pu_count=count,ms=(perf_counter()-start)*1000,info=info,picks=peaks_out)


    def prepare_yolo(self,key,start,ranking):
        import teach_yolo
        if self.neural_engine and not self.species:
            self.neural_engine.prime()
        worker = self.engines.get('C')
        if worker is None:
            if self.species:
                from teach_joint import JointEngine
                worker = JointEngine(self.device,deepcopy(self.species),self.source.pixel)
            else:
                worker = teach_yolo.YoloEngine(self.device,managed=True)
            self.engines['C'] = worker
        if key in self.scores:
            picks,info = self.scores[key]
            # Keep one detector order for gallery edits and similarity queries.
            # An opt-in needs the extra scores. Switching back only needs a copy.
            if worker.get_model(info['model_id']) is not None and (
                    ranking=='yolo' or (info.get('ranking') and
                    worker.get_ranker(info['model_id'],info['ranking_id']) is not None)):
                self.scores.move_to_end(key)
                return self.yolo_result(key,picks,dict(info,cached=True,new_steps=0),start,
                                        detector_only=ranking=='yolo')
            # The score cache can outlive the smaller cache of restorable models.
            del self.scores[key]
        field = key[2]
        images,_,masks = self.inputs(field,'C')
        keep = {field}|{a['field'] for a in self.marks+self.strokes}
        # Source planes are immutable. Do not hand the live LRU or its
        # unrelated test fields to a detector that is about to train.
        pretrained=bool(self.start_model and self.start_model==self.source.pretrained_id)
        return _YoloTask(worker,key,self.version,start,{i:images[i] for i in sorted(keep)},
                         deepcopy(self.marks),deepcopy(self.strokes),masks,self.start_model,self.library,
                         pretrained,(self.source.path.parent,self.model_input) if pretrained else None,ranking)

    def review_picks(self,request,*,training):
        """Resolve a live or explicitly frozen preview to its original detector order."""
        self.check(request)
        field = request.get('field')
        self.field(field,training=training)
        model = request.get('model_id')
        kind = self.model_input
        worker = self.engines.get('C')
        preview = self.preview_yolo
        expired = 'These suggestions expired. Refresh the YOLO preview for this image.'
        if request.get('provisional') is True:
            # A selection can straddle the final response. Resolve it against
            # the exact draft list the user saw, even if the ranking changed.
            v=request.get('frozen_version',self.version)
            draft=next((p for p in reversed(self.proposals)
                        if p['model_id']==model and p['field']==field and p['version']==v),None)
            if (type(request.get('version')) is not int or type(v) is not int
                    or ('frozen_version' in request and v>=self.version)
                    or not draft or draft['version']!=v or self.active_engine!='C'
                    or draft['field']!=field or draft['diameter']!=self.source.diameter
                    or draft['input']!=kind or request.get('input')!=kind
                    or draft['model_id']!=model):
                raise ValueError(expired)
            return draft['picks']
        if (type(request.get('version')) is not int or self.active_engine!='C'
                or not isinstance(model,str) or not model or request.get('input')!=kind
                or worker is None or worker.get_model(model) is None):
            raise ValueError(expired)
        if 'frozen_version' in request:
            # The edit itself still has to match the live label revision. Only
            # the coordinate lookup uses the last completed model's revision.
            version = request['frozen_version']
            snapshot = self.review_snapshot
            if (type(version) is not int or version>=self.version or not snapshot
                    or snapshot.version!=version or snapshot.model_input!=kind
                    or snapshot.diameter!=self.source.diameter or snapshot.model_id!=model):
                raise ValueError(expired)
            labels = snapshot.labels
        else:
            version = self.version
            if (not preview or preview['input']!=kind or preview['version']!=version
                    or preview['model_id']!=model
                    or preview['diameter']!=self.source.diameter*self.source.pixel):
                raise ValueError(expired)
            labels = self.label_digest('C')
        result = self.scores.get((kind,'C',field,self.source.diameter,labels))
        if (not result or result[1]['model_id']!=model
                or result[1].get('score_version')!=version):
            raise ValueError(expired)
        return result[0]

    def review_suggestions(self,request):
        from teach_pick_review import suggestion_group
        picks = self.review_picks(request,training=True)
        # Recheck all current labels and painted regions before applying.
        return suggestion_group(self,request['field'],picks,request.get('indices'),request['op'],
                                species_id(self.species,request))

    def prepare_similarity(self,request):
        """Snapshot pixels and pick identities. A search never creates a label."""
        from teach_similarity import GallerySimilarity
        from yolo_production import validate_score_gap
        picks = self.review_picks(request,training=False)
        field = request['field']
        example = request.get('example')
        if not isinstance(example,dict):
            raise ValueError('Select an example particle.')
        other = example.get('field')
        # An example from a test field is for inspection on that field only.
        row = self.field(other,training=other!=field)
        point = dict(x=number(example.get('x'),0,row['width']),
                     y=number(example.get('y'),0,row['height']))
        source = request.get('source')
        if source not in self.source.sources:
            raise ValueError('Choose an available image source for similarity.')
        cutoff = number(request.get('cutoff'),0,1,inclusive=True)
        gap = validate_score_gap(request.get('min_score_gap'),joint=bool(self.species))
        if self.similarity is None:
            self.similarity = GallerySimilarity()
        # Loading an alternate plane must never change the training input or LRU.
        def plane(i):
            if source==self.model_input and i in self.images:
                return self.images[i]
            return self.source.plane(i,source)
        image = plane(field)
        reference = image if field==other else plane(other)
        k = species_id(self.species,request)
        diameter = diameter_px(self,k)

        def run():
            candidates = [p for p in picks if p.get('species',0)==k and p['score']>=cutoff
                          and (gap is None or (p['score_gap']>0 and p['score_gap']>=gap))]
            cc = self.similarity.score(field,image,candidates,other,reference,point,diameter,source) if candidates else []
            # Client filters the identical list before applying labels, skips or the tile limit.
            response = dict(field=field,version=request['version'],model_id=request['model_id'],
                            source=source,cutoff=cutoff,cc=cc)
            if gap is not None:
                response['min_score_gap'] = gap
            return response
        return picks,run

    def finish_yolo(self,task,result):
        kind,_,field,diameter,labels = task.key
        if (self.version!=task.version or self.model_input!=kind or self.active_engine!='C'
                or self.engines.get('C') is not task.worker or self.source.diameter!=diameter
                or self.label_digest('C')!=labels):
            raise ValueError('YOLO preview superseded. Score the current annotations again.')
        picks,info = result
        if info.get('provisional'):
            if not task.provisional or info.get('trained'):
                raise ValueError('Unexpected provisional model.')
            # Store coordinates only. The final revision, score cache and
            # immutable training parent remain untouched.
            self.proposals.append(dict(field=field,input=kind,version=self.version,diameter=diameter,
                                       model_id=info['model_id'],picks=picks))
            return dict(sample=self.source.name,engine='C',input=kind,version=self.version,
                        field=field,pu_count=None,ms=(perf_counter()-task.start)*1000,
                        info=dict(info,cached=False,diameter_A=diameter*self.source.pixel),picks=picks)
        if task.worker.get_model(info['model_id']) is None:
            raise ValueError('YOLO model expired. Score the current annotations again.')
        info = dict(info,cached=False,map_ms=(perf_counter()-task.start)*1000,
                    diameter_A=diameter*self.source.pixel)
        return self.yolo_result(task.key,picks,info,task.start)

    def yolo_result(self,key,picks,info,start,*,detector_only=False):
        from teach_yolo import DEFAULT_THRESHOLD
        kind,engine,field,diameter,labels = key
        if hasattr(self.engines.get('C'),'activate'):
            self.engines['C'].activate(info['model_id'])
        self.review_snapshot = _ReviewSnapshot(self.version,kind,diameter,labels,info['model_id'])
        # Undo can restore the exact labels and weights. Only fields actually
        # served on this revision can supply indices for grouped edits.
        info = dict(info,score_version=self.version,
                    ranking_available=info.get('ranking_available',bool(info.get('ranking') or info['positives'])))
        self.scores[key] = (picks,info)
        while len(self.scores)>24:
            self.scores.popitem(last=False)
        if detector_only and info.get('ranking'):
            # Retain the full entry for later comparisons. Only expose the
            # selected scores to the browser and production snapshot.
            picks=[{k:v for k,v in p.items() if k!='combined'} for p in picks]
            info=dict(info,ranking='',ranking_id=None)
        self.preview_yolo = dict(version=self.version,input=kind,diameter=info['diameter_A'],
            default_threshold=DEFAULT_THRESHOLD,
            ranking=info.get('ranking',''),ranking_id=info.get('ranking_id'),
            ranking_available=info['ranking_available'],mixed=info.get('mixed',False),
            junk_fields=info.get('junk_fields',0),junk_pixels=info.get('junk_pixels',0),
            **{k:info[k] for k in ('model_id','positives','negatives','strokes','fields')})
        if self.start_model:
            self.preview_yolo.update(start_model=self.start_model,preview_only=info['preview_only'])
        if self.species:
            counts = [0]*len(self.species)
            for mark in self.marks:
                if mark['kind']=='positive':
                    counts[mark.get('species',0)] += 1
            self.preview_yolo.update(species=deepcopy(self.species),species_counts=counts,
                                     ranking_available=False)
        elif self.neural_engine:
            self.neural_engine.review(info['model_id'], self.engines['C'].get_model(info['model_id']))
        return dict(sample=self.source.name,engine=engine,input=kind,version=self.version,field=field,
                    pu_count=None,ms=(perf_counter()-start)*1000,info=info,picks=picks)


class TeachingRoom:
    """One active session. Only its serialized worker can update the session."""
    def __init__(self,journals=None,device='cpu',hub=None,*,studies=True,folder_picker=False):
        self.journals,self.device,self.hub = journals,device,hub
        if hub is not None:
            hub.teaching = self
        self.current = self.owner = None
        self.score_lock = Lock()
        self.similarity_lock = Lock()
        self.import_lock = Lock()
        self.score_revision = None
        self.score_progress = None
        self.locals = {}
        self.folder_picker = folder_picker and hub is None
        self.studies = {}

    def register(self,source):
        if self.hub is not None or source.name in STUDIES:
            raise ValueError('Cannot register that folder')
        self.locals[source.name] = source
        return dict(self.catalog(),selected=source.name)

    def catalog(self):
        if self.hub is not None:
            s = self.hub.sample
            samples = [dict(id=s.real.name,title=s.real.name)] if s is not None and s.encoder!='filament' else []
        else:
            samples = [dict(id=name,title=title) for name,title in self.studies.items()]
            samples.extend(dict(id=s.name,title=s.title) for s in self.locals.values())
        return dict(samples=samples,device=getattr(self.hub,'device',self.device),home='/' if self.hub is not None else None,
                    production=self.hub is not None,
                    folderPicker=self.folder_picker,filamentURL=getattr(self,'filament_url',None))

    def get(self,name):
        if self.hub is not None:
            s = self.hub.sample
            if s is None or s.encoder=='filament' or name!=s.real.name:
                raise ValueError('The open sample changed. Return to the sample hub.')
            if self.owner is not s:
                library = ModelLibrary(getattr(self.hub,'root',s.real.parent)/'.models')
                self.current = TeachingSession(hub_source(s),getattr(s,'device',self.device),library=library)
                self.current.neural_engine = getattr(self.hub, 'neural_engine', None)
                self.owner = s
        else:
            if not isinstance(name,str) or (name not in self.studies and name not in self.locals):
                raise ValueError('Unknown sample')
            if self.current is None or self.current.source.name!=name:
                source = self.locals[name]
                self.current = TeachingSession(source,self.device)
        return self.current

    def http_score(self,req,pool,trainer=None):
        """Run from the HTTP request thread, never the serialized session pool.

        Keep a single fit in flight across all teaching engines. New requests
        can supersede queued fits before they capture any image data. Edits,
        image reads and status calls stay available during a YOLO update.
        """
        token=req.get('progress_id')
        if token is not None and (not isinstance(token,str) or not 1<=len(token)<=64):
            raise ValueError('Invalid preview request.')
        if req.get('engine')=='progress':
            # Only the HTTP thread waits. A progress request cannot start
            # training, select a sample or supersede another revision.
            active=self.score_progress
            if active is None or active[0]!=token:
                return {}
            return active[1]()
        # Keep the historic internal scorers for reproducible comparisons.
        # An old browser tab must never start another engine by accident.
        if req.get('engine') != 'C':
            raise ValueError('This picker uses YOLO. Reload the page to preview your saved labels.')
        def ready():
            hub = self.hub
            if hub is not None and (hub.filaments or hub.busy or hub.training()):
                raise ValueError('Wait for the current operation to finish or pause the run.')

        def admit():
            ready()
            session = self.get(req['sample'])
            selected = session.select_engine(req)
            kind,engine,_,highpass,count,ranking = selected
            revision = (id(session),session.version,kind,engine,highpass,count,ranking)
            if not self.score_revision or self.score_revision[0]!=revision:
                self.score_revision = (revision,object())
            return session,selected,self.score_revision

        def current():
            if (ticket is not self.score_revision or session.version!=req['version']
                    or (self.current is not None and self.current is not session)
                    or (self.hub is not None and self.hub.sample is not self.owner)):
                method = 'YOLO' if selected[1]=='C' else 'Picker'
                raise ValueError(method+' preview superseded. Score the current annotations again.')
            ready()

        def prepare():
            current()
            return session.prepare_score(selected,provisional=req.get('provisional') is True)

        def publish():
            current()
            return session.finish_yolo(task,result)

        def poll():
            interested.set()
            try:
                update=updates.get(timeout=2)
            except Empty:
                return {}
            def deliver():
                active=self.score_progress
                if active is None or active[2] is not progress or update is None:
                    return {}
                current()
                return session.finish_yolo(replace(task,provisional=True),update)
            return pool.submit(deliver).result()

        session,selected,ticket = pool.submit(admit).result()
        with self.score_lock:
            task = pool.submit(prepare).result()
            if not isinstance(task,_YoloTask):
                return task
            # No session-pool task waits on this lock or on the CUDA worker.
            # Keep CUDA's per-thread convolution plans hot across browser
            # connections. Only the HTTP thread waits on this worker.
            progress=None
            if token and task.ranking=='yolo' and getattr(task.worker,'live_previews',False):
                updates,interested=Queue(),Event()
                progress=(interested,updates.put)
                self.score_progress=(token,poll,progress)
            try:
                result = trainer.submit(task.run,progress).result() if trainer is not None else task.run(progress)
            finally:
                self.score_progress=None
                if progress is not None:
                    updates.put(None)
            return pool.submit(publish).result()

    def http_similarity(self,req,pool):
        """Keep CPU correlation off the edit worker. Retain one cache per active sample."""
        def ready():
            hub = self.hub
            if hub is not None and (hub.filaments or hub.busy or hub.training()):
                raise ValueError('Wait for the current operation to finish or pause the run.')
            # A delayed request from another tab must never reopen an old sample.
            session = self.current
            if (session is None or (hub is not None and self.owner is not hub.sample)
                    or req.get('sample')!=session.source.name):
                raise ValueError('The active sample changed. Reload the picker.')
            return session

        def capture():
            session = ready()
            return session,session.prepare_similarity(req)

        def check():
            if ready() is not session or session.review_picks(req,training=False) is not picks:
                raise ValueError('The suggestions changed. Try the search again.')

        with self.similarity_lock:
            session,(picks,run) = pool.submit(capture).result()
            data = run()
            pool.submit(check).result()
            return data

    def import_options(self):
        """Only the sample hub can provide references or read particle jobs."""
        hub=self.hub
        if hub is None or hub.sample is None or hub.sample.encoder=='filament':
            return None
        sample=hub.sample
        manifest=getattr(sample,'manifest',{})
        saved=manifest.get('sources',{}).get('references')
        connected=bool(getattr(hub,'connected',False)) and manifest.get('bridge')!='relion'
        if not (saved or connected):
            return None
        count=sum(len(sample.rows[i]['refs']) for i in sample.training_fields) if saved else 0
        return dict(project=manifest['project'],connected=connected,web_url=getattr(hub,'web_url',None),
                    saved=saved,saved_count=count,
                    saved_alignment='3D' if manifest.get('refined_centres') else 'stored')

    def describe(self,state):
        options=self.import_options()
        if options:
            state['pick_import']=options
        return state

    def http_import(self,req,pool):
        """Read remote metadata outside the single session worker, then recheck ownership."""
        def ready():
            options=self.import_options()
            if not options:
                raise ValueError('Open a particle sample with a connected server or saved references.')
            if self.hub.busy or self.hub.training():
                raise ValueError('Wait for the current operation to finish or pause the run.')
            return options

        def capture():
            options=ready()
            session=self.get(req['sample'])
            session.check(req)
            species_id(session.species,req)
            if req.get('job')=='':
                if not options['saved']:
                    raise ValueError('No saved reference job for this sample.')
            elif not options['connected']:
                raise ValueError('Connect to CryoSPARC to import a job.')
            return session,self.hub.sample,self.hub.info

        def finish():
            from teach_pick_review import preview
            ready()
            if (self.hub.sample is not sample or self.owner is not sample or self.current is not session):
                raise ValueError('The active sample changed. Open the sample and preview again.')
            session.check(req)
            return preview(session,data,species_id(session.species,req))

        if not self.import_lock.acquire(blocking=False):
            raise ValueError('A particle preview is already loading. Try again when it finishes.')
        try:
            from teach_import import read_picks,saved_picks
            session,sample,info=pool.submit(capture).result()
            data=(saved_picks(sample) if req.get('job')=='' else
                  read_picks(sample,req.get('job'),req.get('alignment','stored'),info))
            return pool.submit(finish).result()
        finally:
            self.import_lock.release()

    def post(self,path,req):
        s = self.get(req['sample'])
        if path=='/api/teach/score':
            return s.score(req)
        if path=='/api/teach/edit':
            reply = s.edit(req)
            return reply if 'delta' in reply else self.describe(reply)
        raise ValueError('Unknown teaching endpoint')

    def read(self,path,query):
        if path=='/api/teach':
            return self.catalog(),'application/json'
        # A delayed speculative read must never reopen a previous sample or
        # replace the active session in the standalone picker.
        if path=='/api/teach/image' and query.get('prefetch')==['1']:
            if (self.current is None or self.current.source.name!=query['sample'][0] or
                    (self.hub is not None and self.owner is not self.hub.sample)):
                raise ValueError('The open sample changed.')
        s = self.get(query['sample'][0])
        if path=='/api/teach/state':
            return self.describe(s.state()),'application/json'
        if path=='/api/teach/image':
            field = int(query['field'][0])
            s.field(field)
            kind = query.get('source',[s.source.default_input])[0]
            lp = float(query['lowpass'][0]) if 'lowpass' in query else None
            contrast = float(query.get('contrast',[1.])[0])
            return s.display.png(field,kind,lp,contrast),'image/png'
        raise ValueError('Unknown teaching endpoint')
