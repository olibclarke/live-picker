# SPDX-License-Identifier: AGPL-3.0-only
"""Optional one-class YOLO11n engine for shared Teach annotations.

Positions are pixel centers in the working image measured from its corner.
All labels, including brush regions, are transformed with each training tile.
No object detector imports or downloads occur when using other engines.
"""
from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version, PackageNotFoundError
import json
import math
import os
from pathlib import Path
import platform
import secrets
import sys
from tempfile import TemporaryDirectory, NamedTemporaryFile
from threading import RLock
from time import perf_counter
import urllib.request

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import fast_crops

RECIPE='yolo11n-centers-1'
DEFAULT_THRESHOLD=.60
# The gallery can display all proposals. Only encode the pool used for
# ordinary export. A lower explicit batch cutoff scores that entire pool.
RANK_FLOOR=.10
WEIGHT_SHA='0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
WEIGHT_URL='https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt'
VERSION='8.3.228'
SEED=19031
STEPS=160
SIDE=320
BATCH=8
NETWORK_DIAMETER=72.
BOX=64.
STRIDES=(8,16,32)
JUNK_GUARD=.60*NETWORK_DIAMETER
JUNK_WEIGHT=.05
# Mean fraction of center signal on the normalized particle grid. This is
# an aggregate soft prior, never a target number of detections per image.
CENTER_MASS=0.04803070960111597
_INIT_LOCK=RLock()


def weight_path():
    return Path(os.environ.get('LIVE_PICKER_YOLO_WEIGHTS',
                Path.home()/'.local/share/live-picker/weights/yolo11n.pt')).expanduser()


def _checked_bytes(path):
    with path.open('rb') as f:
        data=f.read(8*1024*1024)
    if sha256(data).hexdigest()!=WEIGHT_SHA:
        raise ValueError('YOLO11n weights failed checksum verification. Check the configured weights file.')
    return data


def prepare_weights():
    """Explicit opt-in, verify before installing and never overwrite an existing file."""
    path=weight_path()
    if path.exists():
        _checked_bytes(path)
        return path
    path.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
    with urllib.request.urlopen(WEIGHT_URL,timeout=90) as src, NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(src.read(8*1024*1024))
        tmp.flush()
        _checked_bytes(Path(tmp.name))
        os.fsync(tmp.fileno())
        os.link(tmp.name,path)
    return path


def device_error(device):
    """Shared device check for particle, joint and filament fits."""
    d=torch.device(device)
    if d.type=='mps':
        if not torch.backends.mps.is_available():
            return 'Metal (MPS) is unavailable. Use native Apple silicon Python with a recent PyTorch build or select --device cpu.'
        try:
            # Tile augmentation needs a private generator, even on machines
            # where older torch builds can already run a Metal forward pass.
            torch.Generator(device=d)
        except (RuntimeError, TypeError, ValueError):
            return 'This PyTorch build lacks MPS generators. Update PyTorch or select --device cpu.'
    elif d.type not in ('cpu','cuda') or (d.type=='cuda' and not torch.cuda.is_available()):
        return 'YOLO requires a CPU, an available CUDA device or Apple Metal (MPS).'
    return ''


def resolve_device(requested, *, local):
    """Choose Metal only for a native, personal Mac process with working MPS."""
    local = local and os.environ.get('LIVE_PICKER_SERVER_WORKER') != '1'
    if requested == 'mps':
        if not local:
            raise ValueError('Metal is for local files and personal RELION projects. CryoSPARC GPU runs require a registered CUDA worker.')
        if reason := device_error('mps'):
            raise ValueError(reason)
    if requested is not None:
        return requested
    if local and sys.platform == 'darwin' and platform.machine() == 'arm64':
        reason = device_error('mps')
        if not reason:
            return 'mps'
        print(f'Using CPU. {reason}', file=sys.stderr)
    return 'cpu'


def _requirements(device):
    reason=device_error(device)
    if reason:
        return reason
    try:
        if version('ultralytics')==VERSION:
            return ''
    except PackageNotFoundError:
        pass
    return f'Install ultralytics=={VERSION} in the picker environment and restart the picker.'


def availability(device, *, start_model=None):
    reason=_requirements(device)
    if not reason and not start_model and not weight_path().is_file():
        reason='Run python live_picker.py --prepare-yolo to install verified YOLO11n weights.'
    return not reason,reason


def _setup(device):
    reason=_requirements(device)
    if reason:
        raise ValueError(reason)
    os.environ.setdefault('YOLO_AUTOINSTALL','false')
    os.environ.setdefault('YOLO_OFFLINE','true')
    try:
        from ultralytics.nn.tasks import DetectionModel,load_checkpoint
    except (ImportError,RuntimeError,OSError) as exc:
        raise ValueError(f'Check the optional YOLO installation. {exc}') from exc
    return DetectionModel,load_checkpoint


def state_id(net):
    return weights_id(net.state_dict())


def weights_id(tensors):
    digest=sha256()
    for k,t in sorted(tensors.items()):
        a=t.detach().cpu().contiguous().numpy()
        if a.dtype.kind=='f' and not np.isfinite(a).all():
            raise ValueError('Nonfinite YOLO parameters')
        digest.update(json.dumps([k,list(a.shape),a.dtype.str]).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def _initialize(model,device):
    model.requires_grad_(True)
    head=model.model[-1]
    if tuple(head.stride.tolist())!=STRIDES or head.reg_max!=16 or head.nc!=80 or head.end2end:
        raise ValueError('Expected YOLO11n with standard COCO detection layers')
    head.nc,head.no=1,65
    head.dfl.requires_grad_(False)
    for tower in head.cv3:
        out=nn.Conv2d(tower[-1].in_channels,1,1)
        nn.init.normal_(out.weight,std=.025)
        nn.init.constant_(out.bias,-2.5)
        tower[-1]=out
    for module in model.modules():
        if isinstance(module,nn.BatchNorm2d):
            module.momentum=.12
    return model.to(device,memory_format=torch.channels_last)


def make_empty(device, *, trainable=False):
    """Reconstruct the single-class detector, keeping the DFL projection fixed."""
    arch,_=_setup(device)
    from ultralytics import __file__ as init
    # Ultralytics resolves the n (nano) scale against its shared yolo11.yaml.
    config=Path(init).resolve().parent/'cfg/models/11/yolo11n.yaml'
    if not config.with_name('yolo11.yaml').is_file():
        raise ValueError('Missing YOLO11 architecture in the installed package')
    with _INIT_LOCK,torch.random.fork_rng(devices=[]):
        model=arch(str(config),ch=3,nc=80,verbose=False)
        model=_initialize(model,device)
        return model if trainable else model.eval().requires_grad_(False)


def _model(weights,device,seed,pretrained=True):
    _,load_checkpoint=_setup(device)
    # Only the pinned release may be unpickled. Load exactly the verified
    # bytes from a private scratch directory, never a user model pathname.
    data=_checked_bytes(Path(weights))
    with _INIT_LOCK,torch.random.fork_rng(devices=[]),TemporaryDirectory() as folder:
        torch.random.default_generator.manual_seed(seed)
        path=Path(folder)/'yolo11n.pt'
        path.write_bytes(data)
        model,_=load_checkpoint(str(path),device='cpu',fuse=False)
        if not pretrained:
            with torch.random.fork_rng(devices=[]):
                for layer in model.modules():
                    if isinstance(layer,(nn.Conv2d,nn.Linear,nn.BatchNorm2d)):
                        layer.reset_parameters()
            model.model[-1].dfl.conv.weight.data.copy_(torch.arange(16).view(1,16,1,1))
        return _initialize(model,device)


def _check_image(image):
    if (not isinstance(image,np.ndarray) or image.ndim!=2 or image.dtype!=np.float32
            or min(image.shape)<2 or not np.isfinite(image).all() or not np.ptp(image)):
        raise ValueError('YOLO expects a finite, nonconstant float32 micrograph')


def geometry(shape,diameter):
    """Return network shape and exact x/y scales after integer rounding."""
    if not np.isfinite(diameter) or diameter<=0:
        raise ValueError('Choose a positive particle diameter')
    scale=NETWORK_DIAMETER/diameter
    if abs(scale-1)<.01:
        scale=1.
    h,w=[max(2,round(n*scale)) for n in shape]
    return (h,w),(w/shape[1],h/shape[0])


def _host_free():
    """Available host RAM, including the common Linux container limit."""
    try:
        import psutil  # installed with Ultralytics
        free = int(psutil.virtual_memory().available)
    except (ImportError,OSError,RuntimeError):
        try:
            free = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        except (ValueError,OSError):
            free = None
    try:
        root = Path('/sys/fs/cgroup')
        limit = int((root/'memory.max').read_text())
        used = int((root/'memory.current').read_text())
        # File pages cached while reading micrographs are reclaimable.
        try:
            stats = dict(line.split() for line in (root/'memory.stat').read_text().splitlines())
            used -= int(stats.get('inactive_file',0))
        except (ValueError,OSError):
            pass
        left = max(0,limit-used)
        free = min(free,left) if free is not None else left
    except (ValueError,OSError):
        pass
    return free


def _cuda_free(device):
    # The local caching allocator can reuse its own idle blocks. Other
    # processes' allocations have already been subtracted by mem_get_info.
    free,_ = torch.cuda.mem_get_info(device)
    return free + max(0,torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device))


def grid_bytes(shapes, *, training):
    """Estimate peak network-side memory before allocating any resized field."""
    sizes = [math.prod(shape) for shape in shapes]
    # Float32 bands plus optional region mask per training field. During
    # normalization, a single field also needs the 6-channel moment filters
    # and their temporaries. Small grids may be concatenated for fast crops.
    resident = 16*sum(sizes)
    peak = resident + 84*max(sizes)
    if training and max(sizes)<=1024**2:
        peak = max(peak,2*resident)
    return peak + (768 if training else 512)*1024**2  # activations and workspace


def check_memory(required,free,kind):
    if free is not None and required > .9*free:
        raise ValueError(f'YOLO needs about {required/2**30:.1f} GiB of {kind} memory '
                         f'({free/2**30:.1f} GiB available). Check the diameter and pixel size, '
                         'use fewer labelled fields or free memory before retrying.')


def check_grid(shapes,device,*,training):
    """Check the actual detector grid, preserving the training and scoring scale."""
    sizes = [math.prod(shape) for shape in shapes]
    if max(sizes)*6 >= 2**31:
        raise ValueError('YOLO grid too large for the six-channel image filters. '
                         'Check the diameter and pixel size or use smaller micrographs.')
    needed = grid_bytes(shapes,training=training)
    # CPU copies of the resize, mask and resampling workspace.
    host = 8*sum(sizes) + 8*max(sizes)
    device = torch.device(device)
    if device.type=='cuda':
        check_memory(needed,_cuda_free(device),'GPU')
    else:
        host += needed
    check_memory(host,_host_free(),'host')


def _resized(a,shape):
    _check_image(a)
    if a.shape==shape:return a
    x=torch.from_numpy(np.array(a,copy=True,order='C'))[None,None]
    return F.interpolate(x,shape,mode='bilinear',align_corners=False,antialias=True)[0,0].numpy()


def _smooth(x, k):
    # The same filter and boundary condition apply before cropping and tiling.
    a = F.avg_pool2d(x, (1, k), 1, (0, k//2), count_include_pad=False)
    return F.avg_pool2d(a, (k, 1), 1, (k//2, 0), count_include_pad=False)


def _channels(frames, device):
    """Three contrast-normalized frequency bands derived from one image."""
    x = torch.as_tensor(np.stack(frames), device=device, dtype=torch.float32)[:, None]
    x = x - x.mean((2, 3), keepdim=True)
    x = x / x.std((2, 3), keepdim=True).clamp_min(1e-6)
    x = torch.cat([_smooth(x, k) for k in (3, 7, 11)], 1)
    avg, second = _smooth(torch.cat((x, x.square()), 1), 81).chunk(2, 1)
    v = (second - avg.square()).clamp_min(0.)
    denom = (v + .12*v.mean((2, 3), keepdim=True)).clamp_min(1e-8).sqrt()
    return (.5 + .17*(x-avg)/denom).clamp(0, 1)


def _lattice(size, device):
    a = torch.arange(size, dtype=torch.float32, device=device) + .5
    y, x = torch.meshgrid(a, a, indexing='ij')
    return torch.stack((x, y), -1)


def _anchors(device):
    centers = [_lattice(SIDE//s, device).reshape(-1, 2)*s for s in STRIDES]
    stride = torch.cat([xy.new_full((len(xy),), s) for xy, s in zip(centers, STRIDES)])
    return torch.cat(centers), stride


def _region_points(samples,field,mask):
    """Bound the crop-location pool. The loss still uses the full region."""
    ids=np.flatnonzero(mask)
    if len(ids):
        ids=ids[np.linspace(0,len(ids)-1,min(len(ids),1024),dtype=int)]
        y,x=np.divmod(ids,mask.shape[1])
        samples.extend((field,u+.5,v+.5) for u,v in zip(x,y))


class _Crops:
    """Draw a marked point then place it randomly inside a rotated tile."""
    def __init__(self, train, labels, device, seed, brush=None, junk=None, *, brush_bits=False, bands=None):
        if not train or set(labels)!=set(train):
            raise ValueError('Provide matching training and label keys')
        keys = list(train)
        self.images=[bands[k] if bands is not None else _channels([train[k]],device) for k in keys]
        self.regions=self.paint_points=self.junk_points=None
        self.brush_bits=brush_bits
        if brush or junk:
            # Store manual (+1 or species bitmask) and weak (-1) regions in a single plane. They
            # use the identical inverse transform and one lookup per anchor.
            self.regions=[]
            painted,weak=[],[]
            for i,k in enumerate(keys):
                plane=np.zeros(train[k].shape,np.int16 if brush_bits else np.int8)
                if junk and k in junk:
                    plane[junk[k]]=-1
                    _region_points(weak,i,junk[k])
                if brush and k in brush:
                    selected=brush[k]>0 if brush_bits else brush[k]
                    plane[selected]=brush[k][selected] if brush_bits else 1
                    _region_points(painted,i,selected)
                self.regions.append(torch.as_tensor(plane,dtype=torch.float32,device=device)[None,None])
            if painted:self.paint_points=torch.tensor(painted,device=device,dtype=torch.float32)
            if weak:
                self.junk_points=torch.tensor(weak,device=device,dtype=torch.float32)
                # Keep rotations, contrast jitter and manual draws unchanged.
                self.junk_rng=torch.Generator(device=device).manual_seed(seed+1)
        # Common review grids fit in one gather and one grid_sample call.
        # Avoid a device synchronization per step to read the field indices.
        first=train[keys[0]]
        if (len(keys)>1 and first.size<=1024**2 and
                all(train[k].shape==first.shape for k in keys)):
            self.images=torch.cat(self.images)
            if self.regions is not None:
                self.regions=torch.cat(self.regions)
        self.fast_images = fast_crops.prepare(self.images)
        length = max(map(len, labels.values()))
        points = np.zeros((len(keys), length, 3), np.float32)
        points[:, :, 2] = -1
        for i, key in enumerate(keys):
            if len(labels[key]):
                points[i, :len(labels[key])] = labels[key]
        self.points = torch.as_tensor(points, device=device)
        self.pos = (self.points[..., 2]==1).nonzero()
        self.neg = (self.points[..., 2]==0).nonzero()
        if not len(self.pos):
            raise ValueError('At least one positive required')
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.device = device
        self.sizes = self.points.new_tensor([train[k].shape[::-1] for k in keys])
        self.grid = (_lattice(SIDE, device)-SIDE/2).reshape(-1, 2)

    @staticmethod
    def _sample(planes,fields,grid,mode,pad):
        if torch.is_tensor(planes):
            return F.grid_sample(planes[fields],grid,mode=mode,padding_mode=pad,align_corners=False)
        # Avoid gathering eight full images per step on large fields.
        if len(planes)==1:
            return F.grid_sample(planes[0].expand(len(fields),-1,-1,-1),grid,mode=mode,
                                 padding_mode=pad,align_corners=False)
        return torch.cat([F.grid_sample(planes[i],g[None],mode=mode,padding_mode=pad,align_corners=False)
                          for i,g in zip(fields.tolist(),grid)])

    def draw(self, anchors, *, selections=None):
        def choose(indices,n,rng=self.rng):
            return indices[torch.randint(len(indices),(n,),device=self.device,generator=rng)]
        if selections is None:
            selections = choose(self.pos, BATCH)
        if len(self.neg):
            selections[-1:] = choose(self.neg, 1)
        fields, ids = selections.unbind(1)
        center = self.points[fields, ids, :2]
        if self.paint_points is not None:
            row=choose(self.paint_points,1)[0]
            center[-2]=row[1:]
            fields[-2]=row[0].long()
        if self.junk_points is not None:
            # One of eight tiles targets an interior, even if the junk is far
            # from all marked centers. Leave both manual rejection slots alone.
            row=choose(self.junk_points,1,self.junk_rng)[0]
            center[-3]=row[1:]
            fields[-3]=row[0].long()
        pts = self.points[fields]
        size=self.sizes[fields,None]
        rand = torch.rand(8, BATCH, device=self.device, generator=self.rng)
        theta = rand[0]*2*math.pi
        flip = torch.where(rand[1]<.5, -1., 1.)
        zoom = .92+.16*rand[2]
        c, s = theta.cos(), theta.sin()
        # Row-vector transform from the output tile back to source pixels.
        matrix = torch.stack((c, -s, s*flip, c*flip),1).reshape(-1,2,2)
        offset = (rand[3:5].T[:, None]-.5)*.65*SIDE
        def source(grid):
            return (grid-offset).bmm(matrix)*zoom[:,None,None]+center[:,None]
        noise = torch.randn((BATCH,3,SIDE,SIDE),device=self.device,generator=self.rng)
        tile = fast_crops.particle(self.fast_images,fields,matrix,offset,zoom,center,rand,noise)
        if tile is None:
            grid = source(self.grid).view(BATCH,SIDE,SIDE,2)
            tile = self._sample(self.images,fields,grid*(2/size[:,None])-1,'bilinear','reflection')
            gain = .8 + .4*rand[5,:,None,None,None]
            bias = .44 + .12*rand[6,:,None,None,None]
            tile = ((tile-.5)*gain+bias+noise*(.025*rand[7,:,None,None,None])).clamp(0,1)
        xy = (pts[...,:2]-center[:,None]).bmm(matrix.transpose(1,2))/zoom[:,None,None]+offset+SIDE/2
        # Reflection fills only the CNN context. No mirrored targets or
        # background penalties are assigned to reflected image locations.
        src = source(anchors-SIDE/2)
        valid = ((src>=0)&(src<size)).all(-1)
        valid &= ((anchors>=16)&(anchors<SIDE-16)).all(-1)
        paint=junk=None
        if self.regions is not None:
            regions=self._sample(self.regions,fields,(src*(2/size)-1)[:,None],'nearest','zeros')[:,0,0]
            if self.paint_points is not None:
                paint=regions.clamp_min(0).long() if self.brush_bits else regions>0
            if self.junk_points is not None:junk=regions<0
        return tile, xy, pts[...,2], valid, BOX/zoom, paint, junk


def _loss(raw, anchors, stride, xy, kind, valid, side, paint=None, junk=None, *, reject_weight=.25):
    """Nearest-center assignment, sparse classification and DFL box fitting.

    An aggregate foreground prior constrains unlabeled locations. Explicit
    rejections and CryoSPARC interiors have separately normalized penalties.
    """
    if isinstance(raw,dict):  # Isolated detector benchmark, modern dense head.
        output = torch.cat((raw['boxes'],raw['scores']),1).float().transpose(1,2)
        if output.shape[-1] not in (5,65) or raw['scores'].shape[1]!=1:
            raise ValueError('Expected four distances or 64 box logits and one score')
    else:
        output = torch.cat([a.flatten(2) for a in raw],2).float().transpose(1,2)
    z = output[...,-1]
    # Bound the temporary B × anchors × labels array on crowded images.
    d2 = idx = neg = None
    for j in range(0,xy.shape[1],128):
        ids = kind[:,None,j:j+128]
        distances = (anchors[:,None]-xy[:,None,j:j+128]).square().sum(-1)
        d, i = distances.masked_fill(ids!=1, 1e8).min(2)
        rejected = distances.masked_fill(ids!=0,1e8).amin(2)<16**2
        if j==0:
            d2, idx, neg = d, i, rejected
        else:
            idx = torch.where(d<d2,i+j,idx)
            d2 = torch.minimum(d,d2)
            neg |= rejected
    if paint is not None:neg |= paint
    known = valid & (d2<32**2)
    neg = valid & neg & (d2>16**2)
    unknown = valid & ~known & ~neg
    support = valid.sum()
    if junk is not None:
        # Ignore weak supervision around positives at the actual zoom. A
        # manual rejection always wins and never incurs a second penalty.
        weak = unknown & junk & (d2>(side[:,None]*(JUNK_GUARD/BOX)).square())
        unknown &= ~weak
        # Exclude junk area from the foreground prior too. A large patch of
        # carbon should not raise the expected particle density on clean ice.
        support = support-weak.sum()
    # The stride-8 head resolves these fixed-size centers most accurately.
    shape = torch.exp(-d2/(2*7.5**2)) * (8./stride).sqrt()
    target = torch.where(known,shape,0.)
    weights = known*(1.+4*target)
    bce = F.binary_cross_entropy_with_logits(z,target,reduction='none')
    cls = (weights*bce).sum()/weights.sum().clamp_min(1)
    background = F.softplus(z)
    rejected = neg.sum().clamp_min(1)
    reject = (background*neg).sum()/rejected
    # Expected mass of centers on the normalized network grid across
    # all strides. Individual tiles may contain more, fewer or no particles.
    rate = (CENTER_MASS
            *sum((8/s)**.5/s**2 for s in STRIDES)/sum(1/s**2 for s in STRIDES))
    mass = ((z.sigmoid()*unknown).sum()+target.sum())/support.clamp_min(1)
    p = mass.clamp(1e-6,1-1e-6)
    penalty = rate*(math.log(rate)-p.log())+(1-rate)*(math.log1p(-rate)-torch.log1p(-p))

    # Train the pretrained box towers with interpolated distances to four
    # edges in each head's own stride units, plus a decoded center residual.
    center = torch.gather(xy,1,idx[...,None].expand(-1,-1,2))
    delta = center-anchors
    goal = (side[:,None,None]*.5+torch.cat((-delta,delta),2))/stride[:,None]
    if output.shape[-1]==5:
        # YOLO26 directly predicts left/top/right/bottom in feature cells.
        offsets = output[...,:4]
        edge_loss = F.smooth_l1_loss(offsets,goal,reduction='none').mean(2)
    else:
        goal = goal.clamp(0,14.999)
        logits = output[...,:64].reshape(*z.shape,4,16)
        prob = logits.log_softmax(-1)
        lo = goal.long()
        frac = goal-lo
        lower = prob.gather(-1,lo.unsqueeze(-1)).squeeze(-1)
        upper = prob.gather(-1,(lo+1).unsqueeze(-1)).squeeze(-1)
        edge_loss = -(lower*(1-frac)+upper*frac).mean(2)
        offsets = (prob.exp()*torch.arange(16,device=z.device)).sum(-1)
    shift = .5*stride[:,None]*(offsets[...,2:]-offsets[...,:2])
    loc = F.smooth_l1_loss(shift/8.,delta/8.,reduction='none').mean(2)
    regw = target * (d2<18**2)
    box = ((.35*edge_loss+.45*loc)*regw).sum()/regw.sum().clamp_min(1)
    loss = cls + reject_weight*reject + (.10/rate)*penalty + box
    if junk is not None:
        # Bound the total penalty and the per-anchor weight relative to an
        # explicit rejection, regardless of the relative sizes of the regions.
        loss = loss + JUNK_WEIGHT*(background*weak).sum()/torch.maximum(weak.sum(),rejected)
    return loss


def _step_groups(model):
    # Keep pretrained low-level filters on a slower learning rate.
    sections = [list(model.model)[:11],list(model.model)[11:-1],[model.model[-1]]]
    return [dict(params=[p for layer in layers for p in layer.parameters() if p.requires_grad],
                 lr=rate,peak=rate) for layers,rate in zip(sections,(.0003,.0009,.002))]


def _prepare(images,marks,strokes,diameter,*,resized=None):
    from teach_unet import painted_pixels
    keys=sorted({m['field'] for m in (*marks,*strokes)})
    train,labels,brush={},{},{}
    for i in keys:
        image=images[i]
        shape,(sx,sy)=geometry(image.shape,diameter)
        train[i]=_resized(image,shape) if resized is None else resized[i]
        ms=[m for m in marks if m['field']==i]
        labels[i]=[[m['x']*sx,m['y']*sy,int(m['kind']=='positive')] for m in ms]
        paths=[s for s in strokes if s['field']==i]
        if paths:
            mask=painted_pixels(image.shape,paths,ms,diameter)
            if mask.any():
                b=torch.from_numpy(mask)[None,None].float()
                brush[i]=F.interpolate(b,size=shape,mode='nearest-exact')[0,0].bool().numpy()
    return train,labels,brush


def _junk_interiors(train,labels,brush,masks):
    """Project eroded source masks conservatively, then reserve manual labels."""
    junk={}
    for i,mask in masks.items():
        h,w=train[i].shape
        if mask.shape==(h,w):
            inside=mask.copy()
        else:
            # Require *all* input pixels touched by the output cell to be
            # interior, including at fractional bin edges on each axis.
            outside=torch.from_numpy(np.logical_not(mask))[None,None].float()
            inside=(F.adaptive_max_pool2d(outside,(h,w))[0,0]==0).numpy()
        if i in brush:
            inside[brush[i]]=False
        for x,y,positive in labels[i]:
            # The extra guard here also keeps the crop sampler off positives.
            r=JUNK_GUARD if positive else 16.
            box=np.s_[max(0,math.floor(y-r)):min(h,math.ceil(y+r)),
                      max(0,math.floor(x-r)):min(w,math.ceil(x+r))]
            iy,ix=np.ogrid[box]
            inside[box][(ix+.5-x)**2+(iy+.5-y)**2<=r*r]=False
        if inside.any():
            junk[i]=inside
    return junk


def native_bf16(device):
    """CUDA tensor allocation may be emulated on cards without BF16 convolutions."""
    device = torch.device(device)
    if device.type!='cuda' or torch.cuda.get_device_capability(device)[0]<8:
        return False
    # PyTorch checks the calling thread's current GPU for BF16 support.
    if device.index is None:
        return torch.cuda.is_bf16_supported()
    with torch.cuda.device(device):
        return torch.cuda.is_bf16_supported()


def _live_preview(progress,steps,shape,device,score):
    """Score at most two snapshots of the visible image. No snapshots on short fits."""
    if progress is None or steps<64:
        return None
    # Two extra forward passes on 64 tiles cost at most 10% of the
    # forward tiles in a normal 160-step fit. Avoid large grids entirely.
    tiles=math.prod(1+math.ceil(max(0,n-SIDE)/200) for n in shape)
    if tiles>64:
        return None
    interested,send=progress
    checkpoints=(steps//2,3*steps//4)
    def preview(net,step):
        if step not in checkpoints or not interested.is_set():
            return
        interested.clear()
        try:
            check_grid([shape],device,training=False)
            # Evaluation can mutate the detection head's cached anchors.
            # Isolate those, batch statistics, training mode and RNG state.
            devices=[device] if device.type=='cuda' else []
            with torch.random.fork_rng(devices=devices),torch.inference_mode():
                picks=score(deepcopy(net).eval())
        except (ValueError,RuntimeError,MemoryError):
            # A temporary shortage of memory or unstable intermediate
            # predictions must not prevent the normal final fit.
            return
        if len(picks)<=4096:
            send((picks,dict(model_id='draft-'+secrets.token_hex(16),steps=step,
                             total_steps=steps,provisional=True,trained=False)))
    return preview


def _train(train,labels,brush,device,weights,seed,steps,*,pretrained=True,junk=None,initial=None,light=False,bands=None,cancel=None,preview=None):
    net=initial if initial is not None else _model(weights,device,seed,pretrained)
    crops=_Crops(train,labels,device,seed,brush,junk,bands=bands)
    anchors,strides=_anchors(device)
    opt=torch.optim.AdamW(_step_groups(net),weight_decay=.0005,fused=device.type=='cuda')
    net.train()
    if light:
        # A handful of corrections should not replace the population statistics
        # of the curated data with those of a single micrograph.
        for layer in net.modules():
            if isinstance(layer,nn.BatchNorm2d):
                layer.eval()
        for group in opt.param_groups:
            group['peak'] *= .05
    # The auxiliary fit is specific to the features it was trained on.
    # A saved model retains it for preview and inference. A new fine-tune
    # reuses the detector but must learn its own rejections.
    if hasattr(net,'rejection_projection'):
        del net.rejection_projection
    correct=light and any(not row[2] for pts in labels.values() for row in pts)
    history=[]
    mixed=native_bf16(device)
    for i in range(steps):
        if cancel is not None and cancel.is_set():
            raise ValueError('YOLO preview superseded. Score the current annotations again.')
        factor=min(1.,(i+1)/8)*(.55+.45*math.cos(math.pi*i/steps))
        for group in opt.param_groups:
            group['lr']=group['peak']*factor
        tile,*targets=crops.draw(anchors)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=mixed):
            raw=net(tile.contiguous(memory_format=torch.channels_last))
        loss=_loss(raw,anchors,strides,*targets,reject_weight=.50 if correct else .25)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        history.append(loss.detach())
        if preview is not None:
            preview(net,i+1)
    values=torch.stack(history).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite YOLO fit')
    net.zero_grad(set_to_none=True)
    net.eval().requires_grad_(False)
    if correct:
        tiles=_rejection_tiles(train,labels)
        if tiles:
            _correct_rejections(net,crops.images,tiles)
    return net,float(values[-1])


def _windows(n):
    """Overlapping 320 px tiles with non-overlapping output ownership."""
    if n<=SIDE:
        return [(0,0,n)]
    moves=math.ceil((n-SIDE)/200)
    offsets=np.linspace(0,n-SIDE,moves+1).round().astype(int).tolist()
    edges=[0]+[(a+SIDE+b)/2 for a,b in zip(offsets,offsets[1:])]+[n]
    return list(zip(offsets,edges,edges[1:]))


def _rejection_tiles(train, labels, limit=128):
    """Choose a bounded set of inference tiles from labelled fields only.

    Keep nearby unmarked proposals as controls. Prioritize rejected sites
    when the number of labelled windows exceeds the replay memory budget.
    The ordinary augmented fit still uses the full label set.
    """
    def spaced(rows,n):
        if len(rows)<=n:return rows
        return [rows[i] for i in np.linspace(0,len(rows)-1,n,dtype=int)]

    marked,context=[],[]
    for i,(key,plane) in enumerate(train.items()):
        points=np.asarray(labels[key],np.float32).reshape(-1,3)
        if not len(points):continue
        h,w=plane.shape
        other=[]
        for y,y0,y1 in _windows(h):
            for x,x0,x1 in _windows(w):
                # Include both owners for detections near a tile boundary.
                nearby=points[(points[:,0]>=x0-25)&(points[:,0]<x1+25)&
                              (points[:,1]>=y0-25)&(points[:,1]<y1+25)]
                row=(i,(x,y,x0,y0,x1,y1),nearby)
                if not len(nearby):
                    other.append(row)
                elif (nearby[:,2]==0).any():
                    marked.append(row)
                else:
                    context.append(row)
        context.extend(spaced(other,12))
    if not marked:return []
    rows=spaced(marked,limit)+spaced(context,max(0,limit-len(marked)))
    return sorted(rows,key=lambda item:(item[0],not len(item[2]),item[1][1],item[1][0]))


def _rejection_kernel(x,centres):
    # For unit vectors this is exp(-6 * squared Euclidean distance).
    return torch.exp(12*((x@centres.T).clamp_max(1.)-1.))


def _suppression_features(features,xy):
    # Mean features within approximately half a particle diameter across
    # the first two levels, plus the deep contextual features.
    grid=xy[:,:,None]*(2./SIDE)-1.
    pools=[]
    for level,k in zip(features,(5,3,1),strict=True):
        level=F.normalize(level,dim=1)
        source=F.avg_pool2d(level,k,1,k//2,count_include_pad=False) if k>1 else level
        pools.append(F.grid_sample(source,grid,align_corners=False,padding_mode='border')[:,:,:,0])
    return torch.cat(pools,1).transpose(1,2)


def _with_features(net, batch):
    """Save the three feature maps before Detect overwrites its input list."""
    features=[]
    def capture(module,args):
        features[:]=args[0]
    hook=net.model[-1].register_forward_pre_hook(capture)
    try:
        decoded=net(batch)[0]
    finally:
        hook.remove()
    return decoded,features


def _projection_features(net,images,tiles):
    """Assign supervision by predicted centre, using the inference tile boundaries."""
    rows=[]
    for start in range(0,len(tiles),16):
        group=tiles[start:start+16]
        crops=[]
        for i,(x,y,*_),_ in group:
            a=images[i].reshape(3,*images[i].shape[-2:])
            crop=a[:,y:y+SIDE,x:x+SIDE]
            h,w=crop.shape[-2:]
            if min(h,w)<SIDE:
                crop=F.pad(crop,(0,SIDE-w,0,SIDE-h),mode='replicate')
            crops.append(crop)
        # Keep one CUDA batch shape across successive edits.
        batch=torch.stack(crops+[crops[-1]]*(16-len(crops))).contiguous(memory_format=torch.channels_last)
        decoded,features=_with_features(net,batch)
        decoded=decoded[:len(group)]
        bounds=decoded.new_tensor([row[1] for row in group])[:,None,:]
        # Focus on the strongest responses in each inference tile.
        score,index=decoded[:,4].topk(min(128,decoded.shape[2]),dim=1)
        local=decoded[:,:2].transpose(1,2).gather(1,index[:,:,None].expand(-1,-1,2))
        xy=local+bounds[:,:,:2]
        valid=((xy>=bounds[:,:,2:4])&(xy<bounds[:,:,4:])).all(-1)
        negative=torch.zeros_like(valid)
        positive=torch.zeros_like(valid)
        pts=np.full((len(group),max(len(row[2]) for row in group),3),-1.,np.float32)
        for i,(_,_,marks) in enumerate(group):
            pts[i,:len(marks)]=marks
        for chunk in xy.new_tensor(pts).split(64,dim=1):
            d2=(xy[:,:,None]-chunk[:,None,:,:2]).square().sum(-1)
            positive|=((chunk[:,None,:,2]==1)&(d2<24**2)).any(2)
            negative|=((chunk[:,None,:,2]==0)&(d2<22**2)).any(2)
        negative &= ~positive
        feats=_suppression_features([f[:len(group)] for f in features],local)
        rows.append(torch.cat((feats,negative[:,:,None],positive[:,:,None],score[:,:,None]),-1)[valid&(score>.06)])
    return torch.cat(rows)


@torch.no_grad()
def _correct_rejections(net, images, tiles):
    """Fit a small radial basis classifier on top of the updated detector.

    Only marked training images enter the fit. Unedited detections are
    controls, with extra weight for accepted centres. Predictions continue
    to use ordinary YOLO coordinates. Each anchor can only lose confidence.
    """
    sample=_projection_features(net,images,tiles)
    x=sample[:,:-3]
    neg,pos,score=sample[:,-3:].T
    if neg.sum()<1 or (1-neg).sum()<5:return
    # Compare feature directions relative to the mean of the review set.
    mu=x.mean(0)
    feat=F.normalize(x-mu,dim=-1)
    indices=torch.where(neg>0)[0]
    # Compress strong responses from each rejected object into a small
    # dictionary using farthest point sampling on the unit sphere.
    centers=feat[indices]
    if len(centers)>64:
        near=score[indices].argmax()
        picks=[]
        distance=centers.new_ones(len(centers))*2
        for _ in range(64):
            picks.append(near)
            distance=torch.minimum(distance,1.-centers@centers[near])
            near=distance.argmax()
        centers=centers[torch.stack(picks)]
    # Regularized weighted least squares. Distribute each class budget
    # across its own examples independently of the number of anchors.
    kernel=_rejection_kernel(feat,centers)
    controls=(1-neg)*(.1+score**3+10*pos)
    weight=neg/neg.sum()+3*controls/controls.sum()
    a=kernel.T*weight
    beta=torch.linalg.solve(a@kernel+.00015*torch.eye(len(centers),device=x.device),a@neg)
    model=x.new_zeros(65,449)
    model[0,:448]=mu
    model[1:1+len(centers),:448]=centers
    model[1:1+len(centers),448]=beta
    if not torch.isfinite(model).all():
        raise ValueError('Nonfinite YOLO rejection fit')
    net.register_buffer('rejection_projection',model)


def _mixed_forward(net, tiles):
    """Use FP16 convolution in the YOLO11 backbone and neck, FP32 in Detect."""
    x, saved = tiles, []
    with torch.autocast('cuda', dtype=torch.float16):
        for layer in net.model[:-1]:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f,int) else [
                    x if i == -1 else saved[i] for i in layer.f]
            x = layer(x)
            saved.append(x if layer.i in net.save else None)
    head = net.model[-1]
    features = [saved[i].float() for i in head.f]
    return head(list(features))[0], features


def _run_model(net,tiles,*,mixed=False):
    if mixed:
        decoded,features=_mixed_forward(net,tiles)
        if not hasattr(net,'rejection_projection'):
            return decoded
    else:
        if not hasattr(net,'rejection_projection'):return net(tiles)[0]
        decoded,features=_with_features(net,tiles)
    model=net.rejection_projection
    xy=decoded[:,:2].transpose(1,2)
    x=_suppression_features(features,xy)
    feat=F.normalize(x-model[0,:448],dim=-1)
    kernel=_rejection_kernel(feat,model[1:,:448])
    # Leave low similarity proposals alone. A response of 0.72 reduces
    # confidence by more than a factor of ten, including on export.
    penalty=F.relu(kernel@model[1:,448]-.60)
    decoded[:,4]*=torch.exp(-22*penalty)
    return decoded


def _grid_nms(rows,spacing):
    """Exact greedy suppression in parallel rounds. Rows are in stable score order."""
    xy = rows[:,:2].astype(np.float64)
    x,y = xy.T
    cells = np.floor_divide(xy,spacing)
    cells -= cells.min(axis=0)
    width,height = map(int,cells.max(axis=0)+3)
    # One empty cell of padding lets all nine lookups use the same offsets.
    if width*height > 200_000:
        return None
    keys = ((cells[:,1]+1)*width+cells[:,0]+1).astype(np.intp)
    offsets = np.array([-width-1,-width,1-width,-1,0,1,width-1,width,width+1])
    grid = np.empty(width*height,dtype=np.intp)
    pending = np.arange(len(rows))
    accepted = np.zeros(len(rows)+1,bool)  # last entry represents an empty cell
    removed = np.zeros(len(rows),bool)
    radius2 = spacing**2
    # A long chain of decreasing scores can resolve only one centre per pass.
    # Bound that case and let the sparse implementation finish from scratch.
    for _ in range(16):
        grid.fill(len(rows))
        here = keys[pending]
        np.minimum.at(grid,here,pending)
        neighbours = grid[here[:,None]+offsets]
        # No earlier pending centre can suppress a winner in its 3x3 neighbourhood.
        winners = pending[neighbours.min(axis=1)==pending]
        accepted[winners] = True
        # Test *every* nearby winner. The highest score can be outside the
        # radius while a second winner is close enough to suppress this row.
        r,c = np.nonzero(accepted[neighbours])
        a,b = pending[r],neighbours[r,c]
        distance2 = (x[a]-x[b])**2 + (y[a]-y[b])**2
        # Preserve Python's strict boundary even if vectorized squaring rounds
        # differently from scalar **2 on a particular platform.
        if np.any(np.abs(distance2-radius2) <= 1e-14*radius2):
            return None
        removed[a[distance2<radius2]] = True
        pending = pending[~removed[pending]]
        if not len(pending):
            return rows[accepted[:-1]]
    return None


def _nms(candidates,spacing,limit=None):
    if not np.isfinite(candidates).all():
        raise ValueError('Nonfinite YOLO prediction')
    rows = candidates[np.argsort(-candidates[:,2],kind='stable')]
    # Keep early exit for capped reviews and bound the dense scratch arrays.
    if (limit is None and 512 <= len(rows) <= 65_536
            and type(spacing) in (int,float) and spacing >= 1):
        selected = _grid_nms(rows,spacing)
        if selected is not None:
            return [dict(x=x,y=y,score=score) for x,y,score in selected.tolist()]
    cells={}
    keep=[]
    for x,y,score in rows.tolist():
        i,j=int(x//spacing),int(y//spacing)
        if any((x-a)**2+(y-b)**2<spacing**2
               for u in range(i-1,i+2) for v in range(j-1,j+2)
               for a,b in cells.get((u,v),())):
            continue
        cells.setdefault((i,j),[]).append((x,y))
        keep.append(dict(x=x,y=y,score=score))
        if limit is not None and len(keep)>=limit:break
    return keep


@torch.inference_mode()
def predict(net,plane,diameter_px,*,limit=None,min_score=None,resized=None,defer_nms=False,mixed=None,
            tile_predictor=None):
    """Decode one plane on the selected particle grid, returning Teach centers."""
    old_h,old_w=plane.shape
    (h,w),(sx,sy)=geometry(plane.shape,diameter_px)
    if resized is None:
        resized=_resized(plane,(h,w))
    elif resized.shape!=(h,w):
        raise ValueError('Resized image does not match the detector grid')
    device=next(net.parameters()).device
    if mixed is None:
        mixed = os.environ.get('LIVE_PICKER_MIXED_INFERENCE')=='1'
    compact = defer_nms and device.type=='cuda' and min_score is not None
    channels=_channels([resized],device)[0]
    if min(h,w)<SIDE:
        channels=F.pad(channels,(0,max(0,SIDE-w),0,max(0,SIDE-h)),mode='replicate')
    windows=[(x,y,x0,y0,x1,y1) for y,y0,y1 in _windows(h) for x,x0,x1 in _windows(w)]
    parts=[]
    for start in range(0,len(windows),24):
        group=windows[start:start+24]
        tiles=torch.stack([channels[:,y:y+SIDE,x:x+SIDE] for x,y,*_ in group])
        if tile_predictor is not None:
            # The Core ML input buffer is contiguous NCHW.
            raw=tile_predictor(tiles)
        else:
            tiles=tiles.contiguous(memory_format=torch.channels_last)
            raw=_run_model(net,tiles,mixed=True) if mixed and device.type=='cuda' else _run_model(net,tiles)
        if compact:
            # Keep original tile and anchor order, including tied scores.
            parts.append(raw[:,[0,1,4]].transpose(1,2))
            continue
        decoded=raw[:,[0,1,4]].transpose(1,2).cpu().numpy()
        if not np.isfinite(decoded).all():
            raise ValueError('Nonfinite YOLO prediction')
        for row,(x,y,x0,y0,x1,y1) in zip(decoded,group):
            row[:,:2]+=(x,y)
            a,b=row[:,0],row[:,1]
            keep=(a>=x0)&(a<x1)&(b>=y0)&(b<y1)
            if min_score is not None:
                # Greedy suppression visits higher scores first. A lower
                # score cannot suppress a passing centre. Match the former
                # Python float comparison even at a float32 cutoff boundary.
                keep &= row[:,2].astype(np.float64)>=min_score
            part=row[keep]
            part[:,:2]/=(sx,sy)
            part[:,:2]=part[:,:2].clip((.5,.5),(old_w-.5,old_h-.5))
            parts.append(part)
    if compact:
        candidates = _compact(torch.cat(parts),windows,min_score).cpu().numpy()
        if not np.isfinite(candidates).all():
            raise ValueError('Nonfinite YOLO prediction')
        candidates[:,:2]/=(sx,sy)
        candidates[:,:2]=candidates[:,:2].clip((.5,.5),(old_w-.5,old_h-.5))
    else:
        candidates = np.concatenate(parts)
    def suppress():
        return _nms(candidates,diameter_px*.4,limit)
    return suppress if defer_nms else suppress()


def _compact(rows, windows, threshold):
    # Round the interval endpoint up to the next representable float if
    # needed. The old path promotes each float32 confidence to float64.
    low = np.float32(threshold)
    if float(low) < threshold:
        low = np.nextafter(low, np.float32(np.inf))
    bounds = rows.new_tensor(windows)[:,None]
    rows[:,:,:2] += bounds[:,:,:2]
    x,y,score = rows.unbind(2)
    owned = ((x>=bounds[:,:,2]) & (x<bounds[:,:,4]) &
             (y>=bounds[:,:,3]) & (y<bounds[:,:,5]))
    # Pass errors to the same finite check, even for discarded proposals.
    return rows[(owned & (score>=float(low))) | ~torch.isfinite(rows).all(2)]


class _TrainingCache:
    """Bounded, per-engine cache of image-only data. Rebuild supervision on every edit."""
    def __init__(self, limit=256*1024**2):
        self.limit=limit
        self.frames=OrderedDict()
        self.size=0

    @staticmethod
    def identify(images, keys, diameter):
        # Check geometry and content even when the source field ID is reused.
        return {i:(i,geometry(images[i].shape,diameter)[0],images[i].shape,
                   sha256(np.ascontiguousarray(images[i])).hexdigest()) for i in keys}

    def prepare(self, images, identities, device):
        resized,bands={},{}
        for i,k in identities.items():
            a,shape=images[i],k[1]
            if k in self.frames:
                self.frames.move_to_end(k)
                resized[i],bands[i],_=self.frames[k]
                continue
            plane=_resized(a,shape)
            weight=plane.nbytes*4
            while self.frames and self.size+weight>self.limit:
                self.size-=self.frames.popitem(last=False)[1][2]
            channels=_channels([plane],device)
            resized[i],bands[i]=plane,channels
            if weight<=self.limit:
                self.frames[k]=(plane,channels,weight)
                self.size+=weight
        return resized,bands


def _extends(old, new):
    if old is None:
        return False
    config,marks,strokes,fields=old
    opts,m,s,images=new
    # An eight-step update samples at most 64 tiles. Keep large imports
    # and heavily annotated images on the regular schedule.
    return (config==opts and len(marks)+len(strokes)<len(m)+len(s)<=32
            and m[:len(marks)]==marks and s[:len(strokes)]==strokes
            and fields.items()<=images.items())


class YoloEngine:
    """Only full, reproducible fits are installed in a managed session."""

    @property
    def two_stage(self):
        return self._managed and os.environ.get('LIVE_PICKER_TWO_STAGE','1')!='0'

    live_previews=two_stage

    def __init__(self,device,*,managed=False):
        self.device=torch.device(device)
        self._models=OrderedDict()
        self._managed=managed
        self._revisions={}
        self._lock=RLock()
        self._frames=_TrainingCache()
        self._parent=None
        self._bank_key=None
        self._bank=None
        self._frozen=None

    def activate(self,model_id):
        # The coordinator publishes a revision only after checking its version.
        # A superseded request cannot silently become the next starting model.
        with self._lock:
            self._parent=next(((key,self._revisions[key])
                              for key,(_,info,_) in reversed(self._models.items())
                              if info['model_id']==model_id and key in self._revisions),None)

    def get_model(self,model_id):
        with self._lock:
            return next((net for net,info,_ in self._models.values() if info['model_id']==model_id),None)

    def get_ranker(self,model_id,ranking_id):
        # The same detector can be used at multiple diameters or with
        # different annotations. Never infer the ranking state from weights alone.
        with self._lock:
            entry=self._models.get(ranking_id)
            return entry[2] if entry and entry[1]['model_id']==model_id else None

    def _calibration(self,source,start_model,diameter):
        if not source:
            return None
        key=(*source,start_model,diameter)
        if key!=self._bank_key:
            import rank_calibration
            folder,kind=source
            self._bank=rank_calibration.load(folder,start_model,kind,diameter)
            self._frozen=None
            self._bank_key=key
        return self._bank

    def score(self,images,marks,field,diameter,*,strokes=(),masks=None,start_model=None,library=None,
              light=False,calibration_source=None,ranking='yolo',provisional=False,cancel=None,progress=None):
        if ranking not in ('yolo','combined'):
            raise ValueError('Choose YOLO only or combined scoring.')
        start=perf_counter()
        positives=sum(m['kind']=='positive' for m in marks)
        if not positives and not start_model:
            raise ValueError('Mark a particle center first.')
        keys=sorted({m['field'] for m in (*marks,*strokes)})
        # Only labeled training fields can contribute masks. Test navigation
        # must never add supervision or change the identity of a fit.
        active={}
        mask_ids={}
        for i in keys:
            mask=masks.get(i) if masks else None
            if mask is None:continue
            if not isinstance(mask,np.ndarray) or mask.dtype!=np.bool_ or mask.shape!=images[i].shape:
                raise ValueError('YOLO needs boolean junk masks on the working micrograph grid.')
            if mask.any():
                active[i]=mask
                mask_ids[i]=sha256(np.ascontiguousarray(mask)).hexdigest()
        # Rejections without centres do not change the saved detector. Avoid
        # copying the same network onto the GPU for every rejected suggestion.
        light = bool(light and start_model and positives)
        # Give larger label sets a proportional budget for drawing corrections.
        steps = min(STEPS,max(8,math.ceil(positives/4))) if light else STEPS
        # A preview can borrow a published detector. A normal managed request
        # always starts again from the original seed or selected library model.
        # The standalone experimental API still supports incremental-only tests.
        experiment=not self._managed and os.getenv('LIVE_PICKER_INCREMENTAL')=='1'
        # Ranking does not change the detector's cache key. Only the plain
        # YOLO view may display a provisional result.
        staged=self.two_stage and not light and 0<len(marks)+len(strokes)<=32
        incremental=(experiment or staged) and bool(positives)
        try_short=experiment or (staged and provisional and ranking=='yolo')
        mixed=os.getenv('LIVE_PICKER_MIXED_INFERENCE')=='1' and self.device.type=='cuda'
        revision=None
        if incremental:
            identities=self._frames.identify(images,keys,diameter)
            revision=((start_model,diameter,light,fast_crops.enabled()),deepcopy(marks),deepcopy(strokes),
                      {i:(identities[i],mask_ids.get(i)) for i in keys})
        bank=(self._calibration(calibration_source,start_model,diameter)
              if ranking=='combined' or not positives else None)
        # Rejections can update the contrastive ranker before the first
        # local positive if the sample already has a pretraining bank.
        can_rank=bool(positives or bank is not None)
        key=sha256(json.dumps([start_model,diameter,marks if can_rank else [],
                               strokes if positives else [],mask_ids if can_rank else {},
                               light,bool(calibration_source),incremental,fast_crops.enabled(),
                               identities if incremental else None],
                              sort_keys=True,allow_nan=False).encode()).hexdigest()
        with self._lock:
            cached=self._models.get(key)
            if cached is not None:
                self._models.move_to_end(key)
            elif not positives:
                # A rejection can change a calibrated ranker without changing
                # the saved detector. Share only the immutable detector, never
                # the ranking fitted to the previous rejections.
                cached=next(((net,info,None) for net,info,_ in self._models.values()
                             if info.get('preview_only') and info['start_model']==start_model),None)
            parent=None
            if incremental and try_short and cached is None and self._parent is not None:
                old_key,old=self._parent
                if _extends(old,revision) and old_key in self._models:
                    prev,old_info,_=self._models[old_key]
                    if old_info.get('depth',0)<6:
                        parent=(prev,old_info)
        transient=self._managed and parent is not None
        if cached is None:
            ok,reason=availability(self.device,start_model=start_model)
            if not ok:raise ValueError(reason)
            options={}
            depth=0
            if parent is not None:
                net=deepcopy(parent[0]).requires_grad_(True)
                net.model[-1].dfl.requires_grad_(False)
                options['initial']=net
                depth=parent[1].get('depth',0)+1
                steps=8
                light=True
            elif start_model:
                # Each revision starts from the same weights with a new optimizer.
                net=library.load('particle',start_model,make_empty(self.device,trainable=bool(positives)))
                options['initial']=net
            loss=None
            junk_pixels=junk_fields=0
            if positives:
                check_grid([geometry(images[k].shape,diameter)[0] for k in keys],self.device,training=True)
                if incremental:
                    resized,options['bands']=self._frames.prepare(images,identities,self.device)
                prepared=_prepare(images,marks,strokes,diameter,**({'resized':resized} if incremental else {}))
                junk=_junk_interiors(*prepared,active)
                junk_pixels=sum(int(np.count_nonzero(a)) for a in junk.values())
                junk_fields=len(junk)
                if junk:options['junk']=junk
                if light:options['light']=True
                if cancel is not None:options['cancel']=cancel
                if progress is not None and self.live_previews and ranking=='yolo' and not light:
                    options['preview']=_live_preview(progress,steps,geometry(images[field].shape,diameter)[0],
                                                       self.device,lambda net: predict(net,images[field],diameter))
                net,loss=_train(*prepared,self.device,weight_path(),SEED+depth,steps,**options)
                del prepared,junk
            prior=dict(positives=positives,negatives=len(marks)-positives,fields=len(keys),
                       junk_pixels=junk_pixels,junk_fields=junk_fields,
                       strokes=len(strokes),recipe=RECIPE,steps=steps if positives else 0,trained=True,
                       device=str(self.device),seed=SEED+depth,loss=loss,model_id=state_id(net),depth=depth)
            if start_model:
                prior.update(start_model=start_model,preview_only=not positives)
            ranker=None
        else:
            net,prior,ranker=cached
            if not positives:
                prior=dict(prior,negatives=len(marks),strokes=len(strokes),fields=len(keys))
        # Scoring is optional and never changes the detector. Cache it
        # alongside the weights so switching order does not retrain YOLO.
        fit_ranker=ranking=='combined' and can_rank and ranker is None
        if fit_ranker:
            import teach_ranking
            # The calibration data and the proposals must be encoded with
            # identical weights, even as the detection model is fine-tuned.
            features=net
            if bank is not None:
                if self._frozen is None:
                    self._frozen=(library.load('particle',start_model,make_empty(self.device))
                                  if positives else net)
                features=self._frozen
            ranker=teach_ranking.fit(features,{i:images[i] for i in keys},marks,active,
                                      diameter,calibration=bank)
        # Never allow the eight-step draft to become a cache hit, a parent
        # for another edit, a saved model or a production snapshot.
        if not transient and (cached is None or fit_ranker):
            with self._lock:
                self._models[key]=net,prior,ranker
                if incremental:
                    self._revisions[key]=revision
                while len(self._models)>4:
                    evicted,_=self._models.popitem(last=False)
                    self._revisions.pop(evicted,None)
        if ranking=='yolo':
            ranker=None
        if not self._managed:
            self.activate(prior['model_id'])
        prior=dict(prior,mixed=mixed,incremental=bool(prior.get('depth')),
                   provisional=transient,trained=not transient,
                   ranking_available=can_rank,ranking=ranker.active if ranker else '',
                   ranking_id=key if ranker else None)
        ready=perf_counter()
        check_grid([geometry(images[field].shape,diameter)[0]],self.device,training=False)
        results=predict(net,images[field],diameter)
        if ranker:
            # NMS returns descending confidence. Keep original indices stable
            # for grouped edits, paused review and rotational CC search.
            n=next((i for i,p in enumerate(results) if p['score']<RANK_FLOOR),len(results))
            if n:
                results=ranker.apply(images[field],results[:n])+results[n:]
        return results,dict(prior,new_steps=0 if cached else prior['steps'],cache_hit=bool(cached),
                            fit_seconds=ready-start,score_seconds=perf_counter()-ready)
