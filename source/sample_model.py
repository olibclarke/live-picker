# SPDX-License-Identifier: AGPL-3.0-only
"""Specimen-specific training, reversible review and export on a binned micrograph grid."""
from hashlib import sha256
import json
from pathlib import Path
import re
import secrets
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch

from app import Session, replay, valid_threshold
from cs_bridge import check_pixels
from engine import anchor_metric, fit_head
from hard_negative import correct_frozen, correct_head
from model import STRIDE, OFFSET, load, save
from real_metrics import aggregate, match
from real_picker import (SCORE, MATCH_A, SUPPORT_A, SIGMA_A, binned_input, display,
                         normalize, peaks, read_json, train)

RECIPE = 'sample-v1'
MINIMUM = 3


def write_json(path, value):
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False,separators=(',',':')))
    tmp.replace(path)


def local_plane(folder, item, key):
    path = (folder/item[key]).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError('Sample file outside the export')
    a = np.load(path,allow_pickle=False)
    if list(a.shape)!=item['shape'] or (key=='mask' and a.dtype!=bool):
        raise ValueError('Unexpected image or mask geometry')
    if key!='mask':
        if a.dtype!=np.float32:
            raise ValueError('Expected a float32 image')
        check_pixels(a, path.name)
    return a


def locations(item, factor):
    h,w = item['shape']
    refs = []
    for f in item['refs']:
        x,y = (np.array(f)*item['native_shape'][::-1]+.5)/factor-.5
        if -.5<=x<w-.5 and -.5<=y<h-.5:
            refs.append(dict(x=float(x),y=float(y)))
    return refs


def supervised(image, labels, pix, mask):
    """Diameter-normalized distances. Overlap is still a centre, unmarked ice is unknown."""
    h,w = (n//2 for n in image.shape[-2:])
    v,u = np.mgrid[:h,:w].astype(np.float32)*STRIDE+OFFSET
    gap = np.full_like(u,np.inf)
    junk = np.full_like(u,np.inf)
    for (x,y),kind in labels.items():
        a = junk if kind=='junk' else gap
        np.minimum(a,np.hypot(u-x,v-y)*pix,out=a)
    pos = gap<=SUPPORT_A
    target = np.where(pos,np.exp(-.5*(gap/SIGMA_A)**2),0.)
    neg = (junk<=140)&(gap>SUPPORT_A)
    if mask is not None:
        pad = np.pad(mask,((0,h*STRIDE-mask.shape[0]),(0,w*STRIDE-mask.shape[1])))
        neg |= pad.reshape(h,STRIDE,w,STRIDE).all((1,3)) & (gap>375)
    return torch.tensor(np.stack((target,pos,neg))[None],dtype=torch.float32)


class Sample(Session):
    def __init__(self, folder, device='cpu', steps=320, *, encoder_weights=None, progress=None):
        from cs_bridge import validate_manifest, MAX_SAMPLE_IMAGES
        self.path = folder/'session.json'
        self.real = folder
        self.steps = steps
        self.config = read_json(folder/'sample.json')
        from encoders import ENCODERS
        self.encoder = self.config.get("encoder","cnn")
        if self.encoder not in ENCODERS:
            raise ValueError("Unknown encoder")
        self.encoder_weights = encoder_weights
        self.frozen = self.encoder != "cnn"
        self.minimum = 1 if self.frozen else MINIMUM
        self.min_threshold = .01 if self.frozen else .30
        self.initial_threshold = .10 if self.frozen else SCORE
        self.cache = None
        data = self.data = folder/'data'
        self.manifest = read_json(data/'manifest.json')
        validate_manifest(self.manifest,self.manifest['project'])
        rows = self.rows = self.manifest['images'][:self.config['fields']]
        self.n = len(rows)
        self.training_fields = list(range(self.config['training']))
        self.eval_fields = list(range(len(self.training_fields),self.n))
        if not 1<=len(self.training_fields)<=self.n<=MAX_SAMPLE_IMAGES:
            raise ValueError(f'Choose 1–{MAX_SAMPLE_IMAGES} fields and at least one training field')
        self.height,self.width = rows[0]['shape']
        self.psize = rows[0]['psize_A']
        self.diameter = self.config['diameter_A']
        self.pix = self.psize*500/self.diameter
        self.review_available = self.manifest.get('review',{}).get('review_available',True)
        minimum = 56 if self.review_available else 8
        if not minimum<=self.diameter/self.psize<=160 or min(self.height,self.width)<64:
            raise ValueError('Re-export near 96 pixels per particle diameter and use fields at least 64 px wide')
        if any(r['shape']!=rows[0]['shape'] or not np.isclose(r['psize_A'],self.psize) for r in rows):
            raise ValueError('Choose images with common geometry and sampling')
        if self.height*self.width*self.n>180_000_000:
            raise ValueError('Use a smaller review subset. Batch inference streams separately.')
        self.geometry = self.n,self.width,self.height,True,self.min_threshold
        self.refs = [locations(r,self.manifest['bin']) for r in rows]
        self.preloaded = {}
        if self.config['seed']:
            self.preloaded = {(round(p['x']),round(p['y'])):'keep' for p in self.refs[0]}
            if not self.preloaded:
                raise ValueError('No reference picks on the first image. Change offset or start manually.')
        self.denoised = None
        self.input_denoised = False
        self.inputs = []
        self.worker = SimpleNamespace(device=torch.device(device),threshold=SCORE)
        self.learning = SimpleNamespace(error=None,busy=False)
        self.directory = folder/'models'
        self.directory.mkdir(exist_ok=True)
        (folder/'display').mkdir(exist_ok=True)
        digest = sha256((folder/'sample.json').read_bytes()+(data/'manifest.json').read_bytes())
        if self.config['input']=='denoised':
            self.denoised = []
        if progress is not None:
            progress(0, self.n)
        for i,item in enumerate(rows):
            raw = local_plane(data,item,'raw')
            digest.update(raw.tobytes())
            if self.denoised is not None:
                raw = local_plane(data,item,'denoised')
                digest.update(raw.tobytes())
                self.denoised.append(f'/real/{i}-denoised.jpg')
            if i in self.training_fields and item.get('mask'):
                digest.update(local_plane(data,item,'mask').tobytes())
            self.inputs.append(binned_input(raw))
            if progress is not None:
                progress(i+1, self.n)
        self.identity = [RECIPE,digest.hexdigest()]
        if self.frozen:
            from encoders import SPECS
            # Reserve space for the inference set and all labelled quarter-turns.
            channels = {"dinov2":768, "dinov3":1344}[self.encoder]
            h,w = self.inputs[0].shape[-2:]
            required = (self.n+4*len(self.training_fields)-1)*h*w*channels
            if required>4*2**30:
                raise ValueError("This frozen review cache exceeds 4 GiB. Choose fewer review fields or a larger bin.")
            self.identity += ["frozen-ridge-v1", SPECS[self.encoder][2]]
        self.events,self.cursor,self.version = [],0,secrets.randbits(44)
        if self.path.is_file():
            journal = read_json(self.path)
            if journal['identity']!=self.identity:
                raise ValueError('The saved session belongs to different inputs')
            self.events,self.cursor,self.version = journal['events'],journal['cursor'],journal['version']
        else:
            write_json(self.path,dict(identity=self.identity,version=self.version,events=[],cursor=0))
        h,w = (n//2 for n in self.inputs[0].shape[-2:])
        self.worker.scores = torch.zeros(self.n,h,w,2,device=device)
        self.original = [[] for _ in rows]
        self.previous = self.previous_comparison = self.key = self.first = self.candidates = None
        self.fields = self.predict(self.events[:self.cursor])
        self.comparison = self.compare(self.fields)

    def review_jpeg(self, i, kind):
        """Only /review needs these files. YOLO displays the float planes directly."""
        if not 0 <= i < self.n or kind not in ('raw','low','denoised'):
            raise ValueError('Unknown review image')
        if kind == 'denoised' and self.denoised is None:
            raise ValueError('Denoised images are unavailable')
        folder = self.real/'display'
        path = folder/f'{i}-{kind}.jpg'
        if not path.is_file():
            # Publish complete files only. Raw and low-pass share a background estimate.
            with TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp)
                if kind == 'denoised':
                    a = local_plane(self.data,self.rows[i],'denoised')
                    frame = (128+37*normalize(a-gaussian_filter(a,35.))).clip(0,255).astype(np.uint8)
                    Image.fromarray(frame).save(stage/path.name,quality=94)
                else:
                    display(local_plane(self.data,self.rows[i],'raw'),stage,i)
                for image in list(stage.iterdir()):
                    image.replace(folder/image.name)
        return path.read_bytes()

    def edit(self, event):
        if not self.review_available:
            raise ValueError("Open Teach & compare for this particle sampling.")
        if isinstance(event,dict) and event.get("action") == "strong":
            if self.learning.busy or type(event.get("enabled")) is not bool:
                raise ValueError("Wait for training and choose a valid correction setting")
            return self._commit(dict(action="strong", enabled=event["enabled"], version=event.get("version")))
        return super().edit(event)

    def explicit(self,events):
        return replay((e for e in events if e["action"]!="strong"),self.n)

    def marks(self,events):
        marks,moved = self.explicit(events)
        for xy,label in self.preloaded.items():
            if xy not in moved[0]:
                marks[0].setdefault(xy,label)
        return marks,moved

    def labels(self,events):
        marks,_ = self.marks(events)
        return {(i,x,y):v for i in self.training_fields for (x,y),v in marks[i].items()}

    def model_path(self,key):
        if not re.fullmatch('[a-f0-9]{64}',key):
            raise ValueError('Invalid model identifier')
        return self.directory/(key+'.npz')

    def examples(self,marks):
        examples = {}
        for i in self.training_fields:
            if not marks[i]:
                continue
            mask = local_plane(self.data,self.rows[i],'mask') if self.rows[i].get('mask') else None
            y = supervised(self.inputs[i],marks[i],self.pix,mask)
            if y[:,1:].any():
                examples[i] = (self.inputs[i].to(self.worker.device),y.to(self.worker.device))
        return examples

    def frozen_cache(self):
        from encoders import FrozenReview, make_encoder
        if self.cache is None:
            encoder = make_encoder(self.encoder,weights=self.encoder_weights,device=self.worker.device)
            self.cache = FrozenReview(encoder,self.inputs)
        return self.cache

    def frozen_fit(self,marks):
        examples = {i:y for i,(_,y) in self.examples(marks).items()}
        return self.frozen_cache().fit(examples)

    def fit(self,output,marks):
        tmp = output.with_suffix('.tmp')
        if self.frozen:
            self.frozen_fit(marks).save(tmp)
            tmp.replace(output)
            return
        examples = self.examples(marks)
        train(self.data,tmp,str(self.worker.device),max(self.steps,len(examples)*16),training_set=examples,protect_sparse=True)
        if not all(torch.isfinite(t).all() for t in load(tmp).parameters()):
            raise ValueError('Nonfinite checkpoint')
        tmp.replace(output)

    def start_fit(self,request,trainer,coordinator):
        if not self.review_available:
            raise ValueError("Open Teach & compare for this particle sampling.")
        if self.learning.busy or request.get('version')!=self.version:
            raise ValueError('Training in progress or stale version. Refresh the review.')
        if self.seeds<self.minimum or not self.pending:
            raise ValueError('At least one training centre and a pending change are needed' if self.frozen else 'At least three training centres and a pending change are needed')
        version = self.version
        events = self.events[:self.cursor]
        marks,_ = self.marks(events)
        identity = self.identity+[self.steps,sorted(self.labels(events).items())]
        key = sha256(json.dumps(identity).encode()).hexdigest()
        self.learning.busy,self.learning.error = True,None
        fut = trainer.submit(self.fit,self.model_path(key),marks)
        fut.add_done_callback(lambda f: coordinator.submit(self.finish_fit,f,key,version))
        return self.training()

    def proposals(self,scores,floor=None):
        from batch_runner import peak_limit
        if floor is None:
            floor = self.min_threshold
        limit = peak_limit((self.height,self.width),self.diameter,self.psize)
        return [[p for p in row if 0<=p['x']<self.width and 0<=p['y']<self.height]
                for row in peaks(scores,self.pix,floor,limit=limit)]

    @torch.no_grad()
    def predict(self,events):
        w = self.worker
        self.strong = next((e["enabled"] for e in reversed(events) if e["action"]=="strong"), False)
        self.strong_used = 0
        marks,moved = self.marks(events)
        active = self.labels(events)
        rounds = [(i,e['key']) for i,e in enumerate(events) if e['action']=='refine']
        self.rounds = len(rounds)
        self.seeds = sum(v!='junk' for v in active.values())
        self.junk = len(active)-self.seeds
        self.exemplars = []
        if self.encoder == "dinov3":
            explicit = self.explicit(events)[0]
            self.exemplars = [(i,x,y) for i in self.training_fields
                              for (x,y),kind in explicit[i].items() if kind in ("keep","overlap")]
        w.threshold = next((e['threshold'] for e in reversed(events) if e['action']=='threshold'),self.initial_threshold)
        key = rounds[-1][1] if rounds else None
        if key:
            committed = self.labels(events[:rounds[-1][0]])
            changes = [(*k,v) for k,v in active.items() if committed.get(k)!=v]
            self.pending = len(changes)+len(committed.keys()-active.keys())
            if self.frozen:
                cache = self.frozen_cache()
                if self.first!=rounds[0][1]:
                    self.first = rounds[0][1]
                    original = cache.restore(self.model_path(self.first))
                    self.original = self.proposals(cache.scores(original))
                # Pending changes include deleted or re-centred marks. Refit from
                # the complete current label set, never from displayed predictions.
                if not self.seeds:
                    w.head = None
                    w.scores[...,0].fill_(-torch.inf)
                    self.unpinned = [[] for _ in self.rows]
                else:
                    w.head = self.frozen_fit(marks) if self.pending else cache.restore(self.model_path(key))
                    if self.strong and self.junk:
                        features = [cache.train[0], *cache.other.unbind()]
                        w.head, stats = correct_frozen(w.head,features,active,self.pix)
                        self.strong_used = stats["used"]
                    w.scores[...,:1].copy_(cache.scores(w.head))
                    self.unpinned = self.proposals(w.scores)
            else:
                if self.key!=key:
                    w.net = load(self.model_path(key),w.device).requires_grad_(False).to(memory_format=torch.channels_last)
                    f = [w.net.encoder(im.to(w.device)) for im in self.inputs]
                    w.features = torch.cat(f).permute(0,2,3,1).contiguous()
                    w.base = torch.cat([w.net.head.weight.flatten(1),w.net.head.bias[:,None]],1).T.contiguous()
                    centres = [(x,y,v) for (i,x,y),v in committed.items() if i==0 and v!='junk']
                    w.metric = anchor_metric(w.features,centres) if centres else torch.eye(len(w.base),device=w.device)
                w.head = fit_head(w.features,w.base,changes,w.metric,sigma=SIGMA_A/self.pix,isolation=False)
                if self.strong and self.junk and self.seeds:
                    # fit_head returns the cached base itself when there are no edits.
                    w.head = w.head.clone()
                    centre, stats = correct_head(w.features,w.head[:,0],active,self.pix)
                    w.head[:,0] = centre
                    self.strong_used = stats["used"]
                torch.addmm(w.head[-1],w.features.flatten(0,2),w.head[:-1],out=w.scores.view(-1,2))
                self.unpinned = self.proposals(w.scores)
                if self.first!=rounds[0][1]:
                    self.first = rounds[0][1]
                    if self.first==key and not changes and not self.strong_used:
                        self.original = self.unpinned
                    else:
                        seed = load(self.model_path(self.first),w.device)
                        logits = torch.cat([seed(a.to(w.device)) for a in self.inputs])
                        self.original = self.proposals(logits.permute(0,2,3,1))
        else:
            self.pending = len(active)
            self.first = None
            w.scores.zero_()
            self.unpinned = self.original = [[] for _ in self.rows]
        self.key = key
        return self.pin(self.filtered(self.unpinned,w.threshold),marks,moved,events)

    @torch.no_grad()
    def pin(self,fields,marks,moved,events=None):
        fields = super().pin(fields,marks,moved)
        events = self.events[:self.cursor] if events is None else events
        explicit = self.explicit(events)[0][0]
        for p in fields[0]:
            xy = p['x'],p['y']
            if xy in self.preloaded and xy not in explicit and xy not in moved[0]:
                p['preloaded'] = True
        return fields

    @torch.no_grad()
    def snapshot(self,path):
        if not self.key or self.learning.busy:
            raise ValueError('Train or finish the model first')
        if self.frozen:
            if self.worker.head is None:
                raise ValueError("Add a training centre before starting the run")
            self.worker.head.save(path)
            return
        net = load(self.model_path(self.key))
        net.head.weight.copy_(self.worker.head[:-1].T[:,:,None,None])
        net.head.bias.copy_(self.worker.head[-1])
        save(net,path)

    def filtered(self,rows,cut):
        return [[p for p in row if p['score']>=cut] for row in rows]

    def summarize(self,rows):
        matches = [match(rr,ref,MATCH_A/self.pix) for rr,ref in zip(rows,self.refs,strict=True)]
        return dict(fields=rows,matches=matches,pooled=aggregate(matches[i] for i in self.eval_fields))

    def target_ready(self):
        # Bound prototype memory to 32 MiB at four views and 2688 floats per view.
        return bool(self.key and self.encoder=="dinov3" and self.cache.target_dims
                    and 0<len(self.exemplars)<=768)

    def target_preview(self,field):
        if not self.target_ready() or not 0<=field<self.n or self.learning.busy:
            raise ValueError("Target sorting requires a trained DINOv3 sample and positive training marks")
        points = self.fields[field]
        ids = [i for i,p in enumerate(points) if p.get("label") is None]
        xy = [(points[i]["x"],points[i]["y"]) for i in ids]
        scores = self.cache.target_scores(field,xy,self.exemplars,self.psize,self.diameter)
        similarities = [None]*len(points)
        for i,score in zip(ids,scores,strict=True):
            similarities[i] = score
        return dict(version=self.version,field=field,scores=similarities,examples=len(self.exemplars))

    def preview(self,version,threshold,mode):
        if (self.version==version and threshold==self.worker.threshold
                and isinstance(mode,str) and re.fullmatch("target-[0-9]{1,3}",mode)):
            return self.target_preview(int(mode[7:]))
        if self.version!=version or not valid_threshold(threshold,self.min_threshold) or mode not in ('review','models','equal'):
            raise ValueError('Refresh the review or choose a valid threshold')
        seed = self.filtered(self.original,threshold)
        model = self.filtered(self.unpinned,threshold)
        if mode=='equal' and self.key:
            candidates = self.proposals(self.worker.scores,.001)
            model = [b[:len(a)] for a,b in zip(seed,candidates)]
            seed = [a[:len(b)] for a,b in zip(seed,model)]
        data = dict(version=version,mode=mode,threshold=threshold,seed=self.summarize(seed),model=self.summarize(model))
        if mode=='review':
            data['review'] = self.summarize(self.pin([r.copy() for r in model],*self.marks(self.events[:self.cursor])))
        return data

    def compare(self,fields):
        sources = self.manifest.get('sources',{})
        cut = self.worker.threshold
        images = [dict(name=r['name'],raw=f'/real/{i}-raw.jpg',low=f'/real/{i}-low.jpg',
                       uid=r['uid'],refs=self.refs[i],match=m)
                  for i,(r,m) in enumerate(zip(self.rows,self.summarize(fields)['matches']))]
        learn = dict(training_fields=self.training_fields,eval_fields=self.eval_fields,budget=None,
                     labels=self.junk+self.seeds,positives=self.seeds,junk=self.junk,pending=self.pending,
                     baseline=self.summarize(self.filtered(self.original,cut))['pooled'],
                     checkpoint='Seed' if self.rounds<=1 else f'Round {self.rounds}',
                     can_revert=bool(self.key and not self.pending),busy=self.learning.busy,error=self.learning.error)
        sample = dict(diameter_A=self.diameter,input=self.config['input'],trained=bool(self.key),seeds=self.seeds,
                      strong=self.strong,strong_used=self.strong_used,
                      target_ready=self.target_ready(),target_examples=len(self.exemplars),
                      has_refs=any(self.refs),minimum=self.minimum,encoder=self.encoder,export_mode='reviewed')
        return dict(title=self.real.name,reference=sources.get('references',''),negative_source=sources.get('mask'),
                    width=self.width,height=self.height,radius=round(275/self.pix),psize=self.psize,threshold=cut,
                    match_radius_px=MATCH_A/self.pix,images=images,learning=learn,sample=sample,
                    pooled=self.summarize(self.filtered(self.unpinned,cut))['pooled'])

    def export(self,version,unreviewed=False):
        if self.version!=version or (unreviewed and not self.key):
            raise ValueError('Refresh the review and check the model revision')
        explicit,moved = self.explicit(self.events[:self.cursor])
        fields = super().pin(self.filtered(self.unpinned,self.worker.threshold),explicit,moved)
        result = []
        for i,(r,field) in enumerate(zip(self.rows,fields)):
            for p in field:
                if p['label'] in ('junk','overlap') or (not unreviewed and (p['x'],p['y']) not in explicit[i]):
                    continue
                x,y = ((np.array([p['x'],p['y']])+.5)*self.manifest['bin']-.5)/r['native_shape'][::-1]
                result.append(dict(uid=r['uid'],x_frac=float(x),y_frac=float(y)))
        return dict(diameter_A=self.diameter,version=version,picks=result)
