# SPDX-License-Identifier: AGPL-3.0-only
"""Sparse centre supervision for an independent, fully convolutional U-Net.

Coordinates start at the image corner. Pixel (i,j) has centre (j+.5,i+.5).
All images in one session are immutable and have the same pixel pitch. A
rectangle means every centre in it has been marked, even when it is empty.
There is no pseudo-labelling, template bank or pretrained model.
"""
from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
import math
from time import perf_counter

import numpy as np
from scipy.ndimage import uniform_filter
import torch
from torch import nn
import torch.nn.functional as F


GRID = 12                  # pixels across a particle on the network grid
SIDE = 32
BATCH = 6
START = 44
UPDATE = 28
SEED = 19031
RECIPE = "click-unet-1"
CACHE = 6
WEAK = .15


class _Conv(nn.Conv2d):
    # Defer initialization to UNet, which owns a private RNG.
    def reset_parameters(self):
        pass


class UNet(nn.Module):
    """Two downsampling levels. Skip connections preserve subparticle detail."""
    def __init__(self):
        super().__init__()
        def conv(a,b):
            return nn.Sequential(_Conv(a,b,3,padding=1),nn.SiLU())
        self.first = nn.Sequential(conv(1,8),conv(8,8))
        self.second = nn.Sequential(nn.AvgPool2d(2),conv(8,12))
        self.centre = nn.Sequential(nn.AvgPool2d(2),conv(12,16),conv(16,16))
        self.up = conv(16+12,12)
        self.final = nn.Sequential(conv(12+8,8),_Conv(8,1,1))
        rng = torch.Generator().manual_seed(SEED)
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m,_Conv):
                    nn.init.kaiming_normal_(m.weight,generator=rng)
                    m.bias.zero_()
            self.final[-1].bias.fill_(-2.)
            self.final[-1].weight.mul_(.35)

    def forward(self,x):
        a = self.first(x)
        b = self.second(a)
        z = self.centre(b)
        z = self.up(torch.cat((F.interpolate(z,scale_factor=2),b),1))
        return self.final(torch.cat((F.interpolate(z,scale_factor=2),a),1))


def create(device="cpu"):
    return UNet().to(device=device,memory_format=torch.channels_last)


def painted_pixels(shape, strokes, marks, diameter):
    """Union of closed, round-ended brush segments on one field's native grid.

    Positions refer to pixel centres. A positive's half-diameter guard only
    removes brush supervision, leaving all independently entered labels intact.
    """
    h,w = shape
    painted = np.zeros(shape,bool)
    def segment(x,y,u,v,r,add):
        box = np.s_[max(0,math.ceil(min(y,v)-r-.5)):min(h,math.floor(max(y,v)+r-.5)+1),
                    max(0,math.ceil(min(x,u)-r-.5)):min(w,math.floor(max(x,u)+r-.5)+1)]
        iy,ix = np.ogrid[box]
        dx,dy = u-x,v-y
        a,b = ix+.5-x,iy+.5-y
        if dx or dy:
            t = np.clip((dx*a+dy*b)/(dx*dx+dy*dy),0.,1.)
            a,b = a-t*dx,b-t*dy
        painted[box][a*a+b*b<=r*r] = add
    for stroke in strokes:
        r = float(stroke["radius"])
        xy = np.asarray(stroke["points"],float)
        if (not 0<r<=max(h,w) or xy.ndim!=2 or xy.shape[1]!=2 or not 2<=len(xy)<=4096
                or not np.all((xy>=0)&(xy<[w,h]))):
            raise ValueError("Invalid negative brush stroke")
        for start,end in zip(xy,xy[1:]):
            # Bound temporary arrays for long diagonal drags across a large field.
            n = max(1,math.ceil(np.max(np.abs(end-start))/max(128.,2*r)))
            if n==1:
                segment(*start,*end,r,True)
            else:
                line = np.linspace(start,end,n+1)
                for a,b in zip(line,line[1:]):
                    segment(*a,*b,r,True)
    for m in marks:
        if m["kind"]=="positive":
            segment(m["x"],m["y"],m["x"],m["y"],.5*diameter,False)
    return painted


def targets(shape, marks, regions, mask, diameter, painted=None):
    """Native-grid soft targets and loss weights for a single annotated field.

    Positive localization bands override any rejection. All other pixels
    outside confirmed rectangles, rejections, paint and weak masks are ignored.
    """
    h,w = shape
    target = np.zeros(shape,np.float32)
    weight = np.zeros_like(target)
    for r in regions:
        x0,y0,x1,y1 = (math.ceil(r[k]-.5) for k in ("x0","y0","x1","y1"))
        weight[y0:y1,x0:x1] = 1.
    complete = int(np.count_nonzero(weight))
    if mask is not None:
        weight[mask & (weight==0)] = WEAK
    if painted is not None:
        weight[painted] = 2.
    for kind in ("negative","positive"):
        positive = kind=="positive"
        radius = .6 if positive else .21
        for mark in marks:
            if mark["kind"] != kind:
                continue
            x,y = mark["x"]-.5,mark["y"]-.5
            r = radius*diameter
            box = np.s_[max(0,math.ceil(y-r)):min(h,int(y+r)+1),
                        max(0,math.ceil(x-r)):min(w,int(x+r)+1)]
            iy,ix = np.ogrid[box]
            d2 = ((ix-x)**2+(iy-y)**2)/diameter**2
            zone = weight[box]
            if positive:
                zone[(zone==WEAK)&(d2<=radius**2)] = 0.
                # Negative shoulders around a marked centre teach localization.
                core = d2 <= .41**2
                peak = np.exp(-d2/(2*.115**2))
                np.maximum(target[box],peak,out=target[box],where=core)
                zone[core] = 1.+4.*target[box][core]
            else:
                zone[d2<=radius**2] = 2.
    return np.stack((target,weight)),complete


def _image(raw,diameter):
    """Antialias at the requested particle scale, then remove slow ice gradients."""
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite image")
    size = tuple(max(1,round(n*GRID/diameter)) for n in raw.shape)
    x = torch.from_numpy(np.array(raw,dtype=np.float32,copy=True,order="C"))[None,None]
    a = F.interpolate(x,size,mode="bilinear",align_corners=False,antialias=True)[0,0].numpy()
    a = a - float(a.mean())
    a /= max(float(a.std()),1.e-8)
    mean = uniform_filter(a,2*GRID+1)
    var = uniform_filter(a*a,2*GRID+1) - mean*mean
    z = (mean-a)/np.sqrt(np.maximum(0,var)+.12)
    return torch.from_numpy(z.clip(-4.,4.))[None,None]


def _prepare(images,marks,regions,masks,diameter,steps,frame,brushes=None):
    """Augment aligned crops in bulk. No full-field target maps are cached."""
    n = steps*BATCH
    rng = np.random.default_rng(SEED+steps)
    positive = [m for m in marks if m["kind"]=="positive"]
    negative = [m for m in marks if m["kind"]=="negative"]
    brushes = brushes or {}
    fields = sorted({m["field"] for m in (*marks,*regions)} | brushes.keys())
    stats = dict(positives=len(positive),negatives=len(negative),fields=len(fields),
                 regions=len(regions),complete_pixels=0,weak_pixels=0,supervised_pixels=0,
                 stroke_pixels=sum(int(np.count_nonzero(a)) for a in brushes.values()),
                 empty_regions=sum(not any(m["field"]==r["field"] and
                      r["x0"]<=m["x"]<r["x1"] and r["y0"]<=m["y"]<r["y1"]
                      for m in positive) for r in regions))
    slots = []
    for items,share in ((negative,.22),(regions,.23)):
        if items:
            order = rng.permutation(len(items))
            slots.extend(items[i] for i in np.resize(order,round(n*share)))
    if brushes:
        # Sample native painted pixels without converting the path to clicks.
        order = rng.permutation(sorted(brushes))
        slots.extend(dict(field=i,paint=True) for i in np.resize(order,round(n*.18)))
    weak = [i for i in fields if i in masks and masks[i].any()]
    if weak:
        slots.extend(dict(field=i,weak=True) for i in np.resize(weak,round(n*.10)))
    slots.extend(positive[i] for i in np.resize(rng.permutation(len(positive)),n-len(slots)))
    rng.shuffle(slots)
    crops = torch.empty((n,3,SIDE,SIDE),dtype=torch.float32)
    for key in fields:
        raw = images[key]
        labels, complete = targets(raw.shape,[m for m in marks if m["field"]==key],
                                   [r for r in regions if r["field"]==key],masks.get(key),diameter,
                                   brushes.get(key))
        weight = labels[1]
        stats["complete_pixels"] += complete
        stats["supervised_pixels"] += int(np.count_nonzero(weight))
        stats["weak_pixels"] += int(np.count_nonzero(weight==WEAK))
        rows = [i for i,item in enumerate(slots) if item["field"]==key]
        if not rows:
            continue
        points = []
        pool = np.flatnonzero(weight==WEAK) if key in weak else None
        paint = np.flatnonzero(brushes[key]) if key in brushes else None
        skipped = []
        for i in rows:
            m = slots[i]
            if "x" in m:
                point = np.array([m["x"],m["y"]])+rng.uniform(-.29,.29,2)*diameter
            elif m.get("paint"):
                y,x = divmod(int(rng.choice(paint)),raw.shape[1])
                point = (x+.5,y+.5)
            elif m.get("weak"):
                if len(pool):
                    y,x = divmod(int(rng.choice(pool)),raw.shape[1])
                    point = (x+.5,y+.5)
                else:
                    # Every nominal weak pixel may have been protected.
                    skipped.append(i)
                    point = (0.,0.)
            else:
                point = rng.uniform([m["x0"],m["y0"]],[m["x1"],m["y1"]])
            points.append(point)
        angle = rng.uniform(-math.pi,math.pi,len(rows))
        flip = rng.choice([-1.,1.],len(rows))
        zoom = rng.uniform(.91,1.09,len(rows))*diameter*SIDE/GRID
        c,s = np.cos(angle)*zoom,np.sin(angle)*zoom
        h,w = raw.shape
        x,y = np.array(points).T
        matrix = np.stack([c/w,-s*flip/w,2*x/w-1,s/h,c*flip/h,2*y/h-1],1)
        grid = F.affine_grid(torch.tensor(matrix,dtype=torch.float32).reshape(-1,2,3),
                             (len(rows),1,SIDE,SIDE),align_corners=False)
        crops[rows,:1] = F.grid_sample(frame(key).expand(len(rows),-1,-1,-1),grid,
                                       align_corners=False,padding_mode="reflection")
        # Nearest sampling avoids spreading supervision across a confirmed edge.
        crops[rows,1:] = F.grid_sample(torch.from_numpy(labels)[None].expand(len(rows),-1,-1,-1),
                                       grid,mode="nearest",align_corners=False)
        crops[skipped,1:] = 0.
    x = crops[:,:1]
    x.mul_(torch.tensor(rng.uniform(.78,1.22,(n,1,1,1)),dtype=torch.float32))
    x.add_(torch.from_numpy(rng.standard_normal(x.shape,dtype=np.float32))*.09)
    return crops.reshape(steps,BATCH,3,SIDE,SIDE),stats


def objective(logits,target,weight):
    """Zero logit gradients on unlabeled pixels and crop padding."""
    item = F.binary_cross_entropy_with_logits(logits,target,reduction="none")
    w = weight[...,7:-7,7:-7]
    # Limit dominance of large empty rectangles. Small weak-only patches
    # retain low influence rather than being renormalized to a full crop.
    mass = w.sum((-2,-1)).clamp_min(120.)
    return ((item[...,7:-7,7:-7]*w).sum((-2,-1))/mass).mean()


@torch.no_grad()
def _adamw(params,step,lr):
    """Fixed AdamW recipe for short fits, avoiding optimizer startup on first click."""
    for p,m,v in params:
        m.lerp_(p.grad,.1)
        v.mul_(.999).addcmul_(p.grad,p.grad,value=.001)
        denom = v.sqrt().div_(math.sqrt(1.-.999**step)).add_(1.e-8)
        p.mul_(1.-lr*.003).addcdiv_(m,denom,value=-lr/(1.-.9**step))


def _fit(net,batches,device,warm,*,loss_fn=None):
    if loss_fn is None:
        loss_fn = objective
    net.train().requires_grad_(True)
    params = [(p,torch.zeros_like(p),torch.zeros_like(p)) for p in net.parameters()]
    data = batches.to(device)
    losses = []
    for step,batch in enumerate(data):
        lr = (.003 if warm else .005)*(.6+.4*math.cos(math.pi*step/len(data)))
        net.zero_grad(set_to_none=True)
        x,t,w = batch.split(1,dim=1)
        loss = loss_fn(net(x.contiguous(memory_format=torch.channels_last)),t,w)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        _adamw(params,step+1,lr)
        losses.append(loss.detach())
    values = torch.stack(losses).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite centre fit")
    net.zero_grad(set_to_none=True)
    return net.eval().requires_grad_(False),values.tolist()


@torch.inference_mode()
def _predict(net,image,shape):
    h,w = image.shape[-2:]
    # A 20-sample halo clears the receptive field. Tile boundaries and all
    # sampling phases are multiples of four for the two pooling levels.
    mode = "reflect" if min(h,w)>23 else "replicate"
    source = F.pad(image,(20,20+(-w)%4,20,20+(-h)%4),mode=mode)
    device = next(net.parameters()).device
    maps = torch.empty((1,1,h,w),device=device)
    for y in range(0,h,384):
        for x in range(0,w,384):
            tile = source[...,y:y+424,x:x+424].to(device).contiguous(memory_format=torch.channels_last)
            height,width = min(384,h-y),min(384,w-x)
            maps[...,y:y+height,x:x+width] = net(tile)[...,20:20+height,20:20+width]
    out = F.interpolate(maps.sigmoid(),shape,mode="bilinear",align_corners=False)[0,0].cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite centre scores")
    return out.clip(0.,1.)


def _put(cache,key,value,size):
    cache[key] = value
    cache.move_to_end(key)
    if len(cache)>size:
        cache.popitem(last=False)
    return value


class UNetEngine:
    """One session with immutable images and deterministic, bounded model reuse.

    Every revision starts from the same first-positive checkpoint, then sees
    all current training labels. Removed labels cannot persist in an update.
    A cache miss rebuilds that two-stage recipe independently of edit history.
    """
    def __init__(self,device="cpu"):
        self.device = torch.device(device)
        self._models = OrderedDict()
        self._frames = OrderedDict()
        self._paint = None
        self._anchor = None
        self.info = {}

    def score(self,images,marks,regions,masks,field,diameter,*,strokes=()):
        if self.device.type == "cuda":
            # A serial review call must be replayable even after cache eviction.
            # Restore the host application's cuDNN policy when this call exits.
            with torch.backends.cudnn.flags(enabled=True,benchmark=False,
                                            deterministic=True,allow_tf32=False):
                return self._score(images,marks,regions,masks,field,diameter,strokes)
        return self._score(images,marks,regions,masks,field,diameter,strokes)

    def _score(self,images,marks,regions,masks,field,diameter,strokes):
        start = perf_counter()
        diameter = float(diameter)
        if not math.isfinite(diameter) or diameter<=0:
            raise ValueError("Invalid diameter")
        masks = masks or {}
        def check(k):
            if (type(k)!=int or k not in images or images[k].ndim!=2
                    or images[k].dtype!=np.float32 or not images[k].size):
                raise ValueError("Expected a float32 micrograph for each selected field")
            return images[k].shape
        shape = check(field)
        rows,rects = [],[]
        for m in marks:
            h,w = check(m["field"])
            x,y = float(m["x"]),float(m["y"])
            if not (0<=x<w and 0<=y<h and m["kind"] in ("positive","negative")):
                raise ValueError("Invalid training mark")
            rows.append(dict(field=m["field"],kind=m["kind"],x=x,y=y))
        for r in regions:
            h,w = check(r["field"])
            x0,y0,x1,y1 = (float(r[k]) for k in ("x0","y0","x1","y1"))
            if not (0<=x0<x1<=w and 0<=y0<y1<=h):
                raise ValueError("Invalid complete region")
            rects.append(dict(field=r["field"],x0=x0,y0=y0,x1=x1,y1=y1))
        grouped,brushes = {},{}
        for stroke in strokes:
            i = stroke["field"]
            check(i)
            grouped.setdefault(i,[]).append(stroke)
        if grouped:
            # Keep just the current rasterization when browsing other images.
            shapes = {i:images[i].shape for i in grouped}
            state = json.dumps([diameter,shapes,grouped,rows],sort_keys=True)
            if self._paint and state==self._paint[0]:
                brushes = self._paint[1]
            else:
                for i,paths in grouped.items():
                    pixels = painted_pixels(shapes[i],paths,[m for m in rows if m["field"]==i],diameter)
                    if pixels.any():
                        brushes[i] = pixels
                self._paint = (state,brushes)
        else:
            self._paint = None
        first = next((m for m in rows if m["kind"]=="positive"),None)
        if not first:
            self.info = dict(trained=False,model_id=None,steps=0,new_steps=0,losses=[],positives=0,
                             negatives=len(rows),regions=len(rects),empty_regions=len(rects),
                             strokes=len(strokes),stroke_pixels=sum(int(p.sum()) for p in brushes.values()))
            return np.zeros(shape,np.float32)
        training = sorted({r["field"] for r in (*rows,*rects)} | brushes.keys())
        mask_ids = {}
        for i in training:
            if i in masks:
                mask = masks[i]
                if mask.dtype!=np.bool_ or mask.shape!=images[i].shape:
                    raise ValueError("Mismatched weak mask")
                mask_ids[i] = hashlib.sha256(np.ascontiguousarray(mask)).hexdigest()
        def frame(i):
            key = i,id(images[i]),diameter
            if key in self._frames:
                self._frames.move_to_end(key)
                return self._frames[key]
            return _put(self._frames,key,_image(images[i],diameter),6)
        def key(markings,boxes,weak,paint=None):
            paint = paint or {}
            fields = {m["field"] for m in (*markings,*boxes)} | paint.keys()
            ids = [id(images[i]) for i in sorted(fields)]
            data = [RECIPE,diameter,ids,markings,boxes,weak]
            if paint:
                data.append({i:hashlib.sha256(p).hexdigest() for i,p in paint.items()})
            raw = json.dumps(data,sort_keys=True).encode()
            return hashlib.sha256(raw).hexdigest()
        anchor = key([first],[],{})
        state = key(rows,rects,mask_ids,brushes)
        steps = 0
        if state in self._models:
            self._models.move_to_end(state)
            net,info = self._models[state]
        else:
            if self._anchor is None or self._anchor[0]!=anchor:
                data,stats = _prepare(images,[first],[],{},diameter,START,frame)
                net,losses = _fit(create(self.device),data,self.device,False)
                self._anchor = anchor,net,dict(stats,losses=losses)
                steps += START
            _,net,info = self._anchor
            if state!=anchor:
                data,stats = _prepare(images,rows,rects,masks,diameter,UPDATE,frame,brushes)
                net,losses = _fit(deepcopy(net),data,self.device,True)
                info = dict(stats,losses=info["losses"]+losses)
                steps += UPDATE
            model_id = hashlib.sha256()
            for weight in net.parameters():
                model_id.update(weight.detach().cpu().contiguous().numpy())
            info = dict(info,model_id=model_id.hexdigest(),steps=len(info["losses"]),trained=True,
                        seed=SEED,recipe=RECIPE,device=str(self.device),diameter=diameter)
            _put(self._models,state,(net,info),CACHE)
        elapsed = perf_counter()-start
        result = _predict(net,frame(field),shape)
        self.info = dict(deepcopy(info),fit_seconds=elapsed,score_seconds=perf_counter()-start-elapsed,
                         new_steps=steps,cache_hit=steps==0,strokes=len(strokes))
        return result
