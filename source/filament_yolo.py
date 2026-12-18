# SPDX-License-Identifier: AGPL-3.0-only
"""Dense filament prediction from YOLO11n-seg P1, P2 and P3 features.

The verified COCO checkpoint is converted once. Fitting, replay and production
accept only numeric arrays, with no dependency on Ultralytics at inference.
"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
import urllib.request

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import filament_cnn as cnn
from filament_cnn import calibration, ridge, ridge_scores, save
from teach_yolo import state_id

RECIPE = 'yolo11n-seg-p123-axis-v1'
URL = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt'
SOURCE_SHA = '55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152'
BACKBONE_SHA = '9d03e9f604b47099ffff2e1b5726508801cadd51bab24d392d8924a3922bf98b'
SEED = cnn.SEED
STEPS = 180
UPDATE_STEPS = 24
UPDATE_RATE = .25
BATCH = cnn.BATCH
SIDE = cnn.SIDE


def weight_path():
    return Path(os.environ.get('LIVE_PICKER_FILAMENT_WEIGHTS',
                 Path.home()/'.local/share/live-picker/weights/yolo11n-seg-backbone.npz')).expanduser()


def availability(device='cpu'):
    d = torch.device(device)
    if d.type not in ('cpu','cuda') or (d.type=='cuda' and not torch.cuda.is_available()):
        return False, 'Filament YOLO requires a CPU or available CUDA device.'
    if not weight_path().is_file():
        return False, 'Run python live_picker.py --prepare-yolo to install the filament weights.'
    return True, ''


def _read(model, path):
    with np.load(path,allow_pickle=False) as f:
        data = {k:torch.from_numpy(f[k]) for k in f.files}
    model.load_state_dict(data,strict=True)
    return model


def _load_encoder(encoder, path):
    if state_id(_read(encoder,path)) != BACKBONE_SHA:
        raise ValueError('YOLO11n-seg backbone failed verification.')
    return encoder


def prepare_weights(source=None):
    """Extract verified segmentation features. Never deserialize external user weights."""
    path = weight_path()
    if path.exists():
        _load_encoder(create('cpu').encoder,path)
        return path
    from teach_yolo import _setup, _INIT_LOCK
    _, load_checkpoint = _setup('cpu')
    if source is None:
        with urllib.request.urlopen(URL, timeout=90) as src:
            data = src.read(8*1024*1024)
    else:
        with Path(source).open('rb') as f:
            data = f.read(8*1024*1024)
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA:
        raise ValueError('YOLO11n-seg release checksum mismatch.')
    with _INIT_LOCK, TemporaryDirectory() as work, torch.random.fork_rng(devices=[]):
        src = Path(work)/'yolo11n-seg.pt'
        src.write_bytes(data)
        net,_ = load_checkpoint(str(src),device='cpu',fuse=False)
        encoder = net.model[:5]
        if state_id(encoder) != BACKBONE_SHA:
            raise ValueError('Unexpected YOLO11n-seg encoder.')
        path.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
        with NamedTemporaryFile(dir=path.parent) as tmp:
            save(tmp.name,encoder)
            _load_encoder(create('cpu').encoder,tmp.name)
            os.link(tmp.name,path)
    return path


class Conv(nn.Module):
    """Convolution, normalization and SiLU as in the serialized YOLO11 stem."""
    def __init__(self, a, b, kernel=3, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(a,b,kernel,stride,padding=kernel//2,bias=False)
        self.bn = nn.BatchNorm2d(b, eps=.001, momentum=.03)

    def forward(self,x):
        # Keep normalization and the subsequent feature interpolation in
        # float32 when CUDA autocasts the convolutions to half precision.
        return F.silu(self.bn(self.conv(x).float()))


class Bottleneck(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.cv1 = Conv(n,n//2)
        self.cv2 = Conv(n//2,n)

    def forward(self,x):
        return x + self.cv2(self.cv1(x))


class SplitBlock(nn.Module):
    """YOLO11n's single-bottleneck C3k2 at expansion 0.25."""
    def __init__(self,n):
        super().__init__()
        self.cv1 = Conv(n,n,1)
        self.cv2 = Conv(n+n//2,n*2,1)
        self.m = nn.ModuleList([Bottleneck(n//2)])

    def forward(self,x):
        left,right = self.cv1(x).chunk(2,dim=1)
        return self.cv2(torch.cat([left,right,self.m[0](right)],dim=1))


def _expand(x):
    # Pixel 0 of every strided feature map is centred on input pixel 0.
    # Interpolate *between* those samples, preserving even pixel locations.
    h,w = x.shape[-2:]
    return F.interpolate(x,size=(2*h-1,2*w-1),mode='bilinear',align_corners=True)


class FilamentYOLO(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(Conv(3,16,stride=2),Conv(16,32,stride=2),
                                     SplitBlock(32),Conv(64,64,stride=2),SplitBlock(64))
        self.deep = Conv(128,32,1)
        self.mid = Conv(96,24)
        self.fine = nn.Sequential(Conv(40,24), Conv(24,16))
        self.centre = nn.Conv2d(16,1,1)
        self.axis = nn.Conv2d(16,2,1)

    def forward(self,x):
        # Twofold sampling retains one P1 feature per original centreline pixel.
        # Pad the trailing edges to 4k+1 samples for exact P3/P2/P1 alignment.
        h,w = x.shape[-2:]
        x = F.pad(x,(0,(1-w)%4,0,(1-h)%4),mode='replicate')
        rgb = (.5 + .16*_expand(x)).clamp(0,1).expand(-1,3,-1,-1)
        p1 = self.encoder[0](rgb)
        p2 = self.encoder[2](self.encoder[1](p1))
        p3 = self.encoder[4](self.encoder[3](p2))
        mid = self.mid(torch.cat([p2,_expand(self.deep(p3))],dim=1))
        z = self.fine(torch.cat([p1,_expand(mid)],dim=1))
        return torch.cat([self.centre(z),self.axis(z)],dim=1)[:,:,:h,:w]


def create(device,seed=SEED,*,pretrained=False):
    # Keep RNG state local to each fit, including when the server is busy.
    with torch.device('meta'):
        net = FilamentYOLO()
    net.to_empty(device='cpu')
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in net.modules():
            if isinstance(layer,nn.BatchNorm2d):
                layer.reset_parameters()
            elif isinstance(layer,nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight,nonlinearity='relu',generator=gen)
                if layer.bias is not None:
                    layer.bias.zero_()
        net.centre.bias.fill_(-1.4)
        net.axis.weight.mul_(.25)
    if pretrained:
        ok,reason = availability(device)
        if not ok:
            raise ValueError(reason)
        _load_encoder(net.encoder,weight_path())
    return net.to(device,memory_format=torch.channels_last)


def restore(path,device='cpu'):
    model = _read(create('cpu'),path)
    if any(not torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError('Nonfinite YOLO checkpoint')
    return model.to(device,memory_format=torch.channels_last).eval().requires_grad_(False)


def training_key(image_hash,labels,width):
    values = [RECIPE,BACKBONE_SHA,cnn.RECIPE,SEED,STEPS,BATCH,SIDE,image_hash,width,
              [[t['kind'],t['points']] for t in labels]]
    return hashlib.sha256(json.dumps(values,sort_keys=True,allow_nan=False).encode()).hexdigest()


def mixed_inference(device):
    return torch.device(device).type=='cuda' and os.environ.get('LIVE_PICKER_MIXED_INFERENCE')=='1'


def fused_training(device):
    return torch.device(device).type=='cuda' and os.environ.get('LIVE_PICKER_FUSED_CROPS')=='1'


def outputs(model,frame,views=4,*,mixed=None):
    if mixed is None:
        mixed = mixed_inference(next(model.parameters()).device)
    return cnn.outputs(model,frame,views,mixed=mixed)


def can_update(old_labels,labels,*,provisional=False):
    """Only append-only edits on the same specimen may reuse fitted weights."""
    return ((provisional or os.environ.get('LIVE_PICKER_INCREMENTAL')=='1') and
            0<len(old_labels)<len(labels) and any(t['kind']=='keep' for t in old_labels) and
            all(a['kind']==b['kind'] and np.array_equal(a['points'],b['points'])
                for a,b in zip(old_labels,labels)))


def train(frame,labels,*,device='cpu',steps=STEPS,seed=SEED,pretrained=True,initial=None,previous=None,
          provisional=False):
    """Fit all labels. previous=(fitted_net, prior_labels) is a same-frame continuation."""
    device = torch.device(device)
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    incremental = previous is not None and can_update(previous[1],labels,provisional=provisional)
    if incremental:
        # Preserve the reviewed checkpoint for undo, concurrent previews and
        # comparisons. New gradients still use every old path and rejection.
        initial = deepcopy(previous[0]).to(device)
        steps = min(steps,UPDATE_STEPS)
        seed += len(labels)
    if initial is None:
        net = create(device,seed,pretrained=pretrained)
        initial_encoder = BACKBONE_SHA if pretrained else None
    else:
        # The caller provides a private copy. Start a new optimizer and crop
        # schedule for the target, retaining the pretrained stem's slower rate.
        net = initial.train().requires_grad_(True)
        initial_encoder = state_id(net.encoder)
        pretrained = True
    source = cnn.crops(frame,labels,steps,device,seed,
                       cache=os.environ.get('LIVE_PICKER_INCREMENTAL')=='1')
    gen = torch.Generator(device=device).manual_seed(seed+1)
    # The stem receives a smaller update. Freeze COCO normalization statistics,
    # not the convolutional kernels or the affine scale and bias.
    if pretrained:
        net.encoder.eval()
    groups = [{'params':net.encoder.parameters()},
              {'params':[p for name,p in net.named_parameters() if not name.startswith('encoder.')]}]
    opt = torch.optim.AdamW(groups,lr=.002,weight_decay=.01,foreach=device.type=='cuda')
    history = []
    for k in range(steps):
        ex = cnn.batch(source,k,gen)
        opt.zero_grad(set_to_none=True)
        pred = net(ex[0])
        centre,angle = cnn.losses(pred,ex)
        loss = centre+.34*angle
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        rate = .0002+.0018*.5*(1+math.cos(math.pi*k/steps))
        if incremental:
            rate *= UPDATE_RATE
        opt.param_groups[0]['lr'] = .1*rate if pretrained else rate
        opt.param_groups[1]['lr'] = rate
        opt.step()
        if k%20==0 or k==steps-1:
            history.append(torch.stack([centre.detach(),angle.detach()]))
    log = torch.stack(history).cpu().numpy()
    if not np.isfinite(log).all() or not torch.stack([torch.isfinite(p).all() for p in net.parameters()]).all():
        raise ValueError('Nonfinite YOLO fit')
    return net.eval().requires_grad_(False),dict(seconds=time.perf_counter()-start,device=str(device),
        seed=seed,steps=steps,batch=BATCH,params=sum(p.numel() for p in net.parameters()),
        losses=log.tolist(),torch=str(torch.__version__),recipe=RECIPE,
        initial_encoder=initial_encoder,incremental=incremental)
