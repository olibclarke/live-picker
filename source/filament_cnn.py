# SPDX-License-Identifier: AGPL-3.0-only
"""Train a small dense centreline and axial-orientation CNN from sparse polylines.

Only a single normalized Frame and the explicit training labels enter train().
Distances are in internal-grid pixels. Angles use image axes, modulo pi.
"""
from pathlib import Path
import hashlib
import json
import math
import time
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from filament_model import Frame, Ridge, resample

RECIPE = 'filament-cnn-v2'
SEED = 6293
STEPS = 320
BATCH = 12
SIDE = 40


class LineNet(nn.Module):
    """No striding or global normalization. Each output sees 21 x 21 pixels."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 7, padding=3), nn.SiLU(),
            nn.Conv2d(16, 16, 5, padding=2), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.SiLU())
        self.centre = nn.Conv2d(16, 1, 1)
        self.axis = nn.Conv2d(16, 2, 1)

    def forward(self, x):
        z = self.encoder(x)
        return torch.cat((self.centre(z), self.axis(z)), dim=1)


def targets(frame, labels, *, cache=False):
    """Labels in a narrow tube of each open polyline, with axial tangent targets.

    Unmarked regions and extrapolations beyond the ends have zero loss weight.
    A positive trace wins where supervised bands meet rejected examples.
    """
    h,w = frame.pixels.shape
    width = frame.width
    # Keep one immutable set of rasterized paths on the training frame only.
    # The planes depend on geometry, never on the image intensities.
    cache = cache and 20*h*w <= 32*1024**2
    offset = 0
    if cache:
        grid = h,w,width,frame.scale
        signatures = []
        for t in labels:
            p = np.asarray(t['points'],float)
            signatures.append((t['kind'],p.shape,hashlib.sha256(p.tobytes()).digest()))
        signatures = tuple(signatures)
        saved = getattr(frame,'_target_prefix',None)
        if saved and saved[0]==grid and signatures[:len(saved[1])]==saved[1]:
            offset = len(saved[1])
            closest,junk,axis = (a.copy() for a in saved[2])
            anchors = {k:list(paths) for k,paths in saved[3]}
    if not offset:
        closest = np.full((h,w), np.inf)
        junk = np.zeros((h,w), np.float32)
        axis = np.zeros((2,h,w), np.float32)
        anchors = {'keep':[], 'junk':[]}
    for label in labels[offset:]:
        kind = label['kind']
        xy = np.asarray(label['points'],float)/frame.scale
        if kind not in anchors or xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<2 or not np.isfinite(xy).all():
            raise ValueError('Invalid training trace')
        # Consistent nearest-edge ties at a vertex and identical random
        # training centres when the clicks are supplied in reverse.
        if tuple(xy[-1]) < tuple(xy[0]):
            xy = xy[::-1]
        anchors[kind].append(resample(xy,.35*width))
        for a,b in zip(xy[:-1],xy[1:]):
            delta = b-a
            length = np.linalg.norm(delta)
            if length<1.e-6:
                continue
            dx,dy = delta/length
            x0,y0 = np.maximum(0,np.floor(np.minimum(a,b)-width).astype(int))
            x1,y1 = np.minimum([w,h],np.ceil(np.maximum(a,b)+width).astype(int)+1)
            if x1<=x0 or y1<=y0:
                continue
            region = np.s_[y0:y1,x0:x1]
            y,x = np.mgrid[region]
            along = ((x-a[0])*dx + (y-a[1])*dy)
            distance = np.hypot((x-a[0])-dx*along.clip(0,length),
                                (y-a[1])-dy*along.clip(0,length)) / width
            if kind=='junk':
                np.maximum(junk[region], np.exp(-.5*(distance/.22)**2),out=junk[region])
                continue
            # Do not penalize a plausible continuation beyond an endpoint.
            interior = (along>=0) & (along<=length)
            near = (distance<closest[region]) & (interior | (distance<=.14))
            closest[region][near]=distance[near]
            axis[0][region][near]=dx*dx-dy*dy
            axis[1][region][near]=2*dx*dy
    if not anchors['keep']:
        raise ValueError('Keep at least one filament to train the CNN')
    if cache:
        planes = closest,junk,axis
        paths = tuple((k,tuple(a)) for k,a in anchors.items())
        for a in (*planes,*anchors['keep'],*anchors['junk']):
            a.setflags(write=False)
        frame._target_prefix = grid,signatures,planes,paths
    centre = np.exp(-.5*(closest/.145)**2)
    support = (closest<=.80)
    weight = np.where(support,1.+1.8*centre,3.*junk)
    orient = np.exp(-.5*(closest/.22)**2)*support
    y = np.stack([frame.pixels,centre*weight,weight,axis[0]*orient,axis[1]*orient,orient])
    return y.astype('f'),anchors


def rotate_axis(c,s,angle,flip):
    """Pull an undirected source tangent back through R(angle) diag(1, flip)."""
    u,v = torch.cos(2*angle),torch.sin(2*angle)
    return c*u+s*v, (s*u-c*v)*flip


def crops(frame, labels, steps, device, seed, *, cache=False):
    y,groups = targets(frame,labels,cache=cache)
    data = torch.from_numpy(y).to(device)[None]
    n = steps*BATCH
    rng = np.random.default_rng(seed)
    points = np.empty((n,2),'f')
    # Uniform over paths, then over arc length. A few interactive rejects
    # get a reserved quarter of the examples independent of path length.
    reject = rng.random(n)<.25 if groups['junk'] else np.zeros(n,bool)
    for name, flag in [('keep',~reject),('junk',reject)]:
        paths = groups[name]
        if paths:
            which = rng.integers(len(paths),size=n)
            for i,p in enumerate(paths):
                sel = (which==i)&flag
                points[sel] = p[rng.integers(len(p),size=sel.sum())]
    points += rng.uniform(-.5,.5,points.shape)*frame.width
    angle = rng.uniform(-math.pi,math.pi,n)
    flip = rng.choice([-1.,1.],n)
    zoom = rng.uniform(.86,1.16,n)
    c,s = np.cos(angle)*zoom,np.sin(angle)*zoom
    # grid_sample with align_corners=False. The centre maps to the same
    # subpixel coordinate in image and target maps for every transformation.
    h,w = frame.pixels.shape
    matrix = np.stack([SIDE*c/w,-SIDE*s*flip/w,(2*points[:,0]+1)/w-1,
                       SIDE*s/h,SIDE*c*flip/h,(2*points[:,1]+1)/h-1],1)
    def tensor(x,*dims):
        return torch.as_tensor(x,device=device,dtype=torch.float32).view(steps,BATCH,*dims)
    return (data, tensor(matrix,2,3),tensor(angle,1,1),tensor(flip,1,1),
            tensor(rng.uniform(.8,1.20,n),1,1),tensor(rng.uniform(.05,.55,n),1,1))


def batch(source,k,generator):
    data,matrix,angle,flip,contrast,noise = source
    grid = F.affine_grid(matrix[k], (BATCH,1,SIDE,SIDE),align_corners=False)
    noise_map = torch.randn((BATCH,SIDE,SIDE),device=data.device,generator=generator)
    if data.is_cuda:
        import fast_crops
        fused = fast_crops.filament(data,grid,angle[k],flip[k],contrast[k],noise[k],noise_map)
        if fused is not None:
            return fused
    im,positive,weight,c,s,orient = F.grid_sample(
        data.expand(BATCH,-1,-1,-1),grid,align_corners=False).unbind(1)
    c,s = rotate_axis(c,s,angle[k],flip[k])
    im = im*contrast[k]+noise_map*noise[k]
    return im[:,None],positive,weight,c,s,orient


def losses(pred, example):
    # The inner window ignores artificial edges of each training crop.
    z,dx,dy = pred[:,:,10:-10,10:-10].unbind(1)
    hit,w,c,s,mass = (v[:,10:-10,10:-10] for v in example[1:])
    centre = (F.softplus(z)*w - z*hit).sum()/w.sum().clamp_min(1.)
    # MSE on the doubled unit vector. The target is mass-weighted before
    # resampling so opposite tangents across the pi boundary agree.
    axis = ((dx.square()+dy.square()+1)*mass - 2*(dx*c+dy*s)).sum()/mass.sum().clamp_min(1.)
    return centre,axis


def create(device, seed=SEED):
    # Meta construction avoids consuming the global torch RNG in the live server.
    with torch.device('meta'):
        model = LineNet()
    model.to_empty(device='cpu')
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m,nn.Conv2d):
                nn.init.kaiming_normal_(m.weight,nonlinearity='relu',generator=gen)
                m.bias.zero_()
        model.centre.bias.fill_(-1.4)
        model.axis.weight.mul_(.25)
    return model.to(device,memory_format=torch.channels_last)


def train(frame, labels, *, device='cpu', steps=STEPS, seed=SEED):
    device = torch.device(device)
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    net = create(device,seed)
    source = crops(frame,labels,steps,device,seed)
    generator = torch.Generator(device=device).manual_seed(seed+1)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01,
                            foreach=device.type=='cuda')
    history = []
    for k in range(steps):
        ex = batch(source,k,generator)
        opt.zero_grad(set_to_none=True)
        centre,angle = losses(net(ex[0]),ex)
        loss = centre+.34*angle
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.param_groups[0]['lr'] = .0002+.0018*.5*(1+math.cos(math.pi*k/steps))
        opt.step()
        if k%20==0 or k==steps-1:
            history.append(torch.stack([centre.detach(),angle.detach()]))
    log = torch.stack(history).cpu().numpy()
    if not np.isfinite(log).all() or not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError('Nonfinite filament CNN fit')
    duration = time.perf_counter()-start
    return net.eval().requires_grad_(False),dict(seconds=duration,device=str(device),seed=seed,
            steps=steps,batch=BATCH,params=sum(p.numel() for p in net.parameters()),
            losses=log.tolist(),torch=str(torch.__version__))


@torch.inference_mode()
def outputs(model,frame,views=4,*,mixed=False):
    """Average de-rotated logits and axial vectors over quarter turns."""
    x = torch.from_numpy(frame.pixels)[None,None].to(next(model.parameters()).device)
    total = None
    # Accumulate logits and direction vectors in float32 before calibration.
    context = torch.autocast('cuda',dtype=torch.float16) if mixed and x.is_cuda else nullcontext()
    with context:
        for k in range(views):
            crop = torch.rot90(x,k,(2,3)).contiguous(memory_format=torch.channels_last)
            p = torch.rot90(model(crop).float(),-k,(2,3))
            if k%2:
                p[:,1:].neg_()
            if total is None:
                total=p.contiguous()
            else:
                total.add_(p)
    return (total[0]/views).cpu().numpy()


def ridge_scores(out):
    # The length of the regressed unit vector is lower where directions
    # disagree. Use it as a small confidence boost for a centreline logit.
    return out[0]+.5*np.minimum(1.,np.hypot(out[1],out[2]))


def calibration(frame,out):
    """Training image only. Normalize ridge evidence to the linker's scale."""
    values = ridge_scores(out)[frame.valid]
    if len(values)<64 or not np.isfinite(values).all():
        raise ValueError('Too few usable pixels to calibrate this fit')
    q=np.percentile(values,[5,50,90,99,99.9])
    if np.any(np.diff(q)<1.e-6):
        raise ValueError('No variation in fitted responses')
    return q.tolist()


def ridge(frame,out,levels):
    a = ridge_scores(out)
    value = np.interp(a,levels,[.05,1.05,2.25,3.25,4.05]).astype('f')
    # Keep strong maxima distinct, including on very clear filaments.
    high = a>levels[-1]
    value[high] += (.8/(levels[-1]-levels[-2]))*(a[high]-levels[-1])
    return Ridge(np.where(frame.valid,value,-1),.5*np.arctan2(out[2],out[1]),
                 frame.scale,frame.width,frame.pixels)


def save(path,model):
    with Path(path).open('wb') as stream:
        np.savez(stream,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})


def restore(path,device='cpu'):
    net = create(device)
    with np.load(path,allow_pickle=False) as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return net.eval().requires_grad_(False)


def training_key(image_hash,labels,width):
    return hashlib.sha256(json.dumps([RECIPE, SEED, STEPS, BATCH, SIDE, image_hash, width,
                          [[t['kind'],t['points']] for t in labels]],sort_keys=True,allow_nan=False).encode()).hexdigest()
