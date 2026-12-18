# SPDX-License-Identifier: AGPL-3.0-only
"""Positive-unlabeled training for the center U-Net.

Use the mean foreground probability over the unknown area as a soft constraint,
with known target mass accounted for. User rejections remain supervised negatives.
No reference picks, downstream selections or pseudo-labels enter the objective.
"""
from collections import OrderedDict
from functools import partial
from hashlib import sha256
import json
import math
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

import teach_field
import teach_unet as u

RECIPE = 'pu-fields-160'
STEPS = 160
SCALE = 2/3


def expected_mass(expected_count,diameter,shape):
    """Mean target value for a nominal count of truncated Gaussian centers."""
    if type(expected_count) is not int or not 1<=expected_count<=10000:
        raise ValueError('Enter an expected particle count between 1 and 10,000.')
    # Match the positive shape from teach_unet.targets in working image pixels.
    sigma = .115*diameter
    area = 2*math.pi*sigma**2 * (-math.expm1(-.5*(.41/.115)**2))
    rate = expected_count * area / math.prod(shape)
    if not 0<rate<1:
        raise ValueError('Expected particle count is incompatible with this image and diameter.')
    return rate


def objective(logits,target,weight,*,rate,strength=.10,reject=.25):
    """Labeled BCE + GE-KL on the minibatch + explicit rejection penalty.

    Positive weights designate labeled pixels. Negative weights designate
    unknown locations. Zeroes are padding, excluded from both terms. The center
    mass is averaged across the batch, so individual empty images are allowed.
    """
    z,y,w = [a[...,7:-7,7:-7] for a in (logits,target,weight)]
    losses = F.binary_cross_entropy_with_logits(z,y,reduction='none')
    known = w.clamp_min(0)
    supervised = ((losses*known).sum((-2,-1))/known.sum((-2,-1)).clamp_min(120.)).mean()
    # Match the existing target encoder. A large mask must not drown out a
    # single rejection. Positive Gaussian shoulders take precedence on overlap.
    denied = (w==2.) & (y==0.)
    hard = (losses*denied).sum()/denied.sum().clamp_min(1)
    # Treat already labeled pixels as known, including confirmed empty regions.
    # No per-pixel background target is ever assigned to an unknown location.
    valid = (w!=0).sum().clamp_min(1)
    mass = ((z.sigmoid()*(w<0)).sum()+(y*(w>0)).sum())/valid
    q = mass.clamp(1.e-7,1.-1.e-7)
    kl = rate*(math.log(rate)-q.log())+(1-rate)*(math.log1p(-rate)-torch.log1p(-q))
    # Scaling by rate makes the penalty comparable for different particle sizes.
    return supervised+reject*hard+(strength/rate)*kl*(w<0).any()


def fit(images,marks,regions,masks,diameter,device,expected_count,*,strokes=(),steps=STEPS,
        seed=u.SEED,library=u,strength=.10,reject=.25):
    """Fit at the requested learning diameter. Prediction spacing is unchanged."""
    keys=sorted({p['field'] for p in [*marks,*strokes,*regions]})
    if not keys or not any(p['kind']=='positive' for p in marks):
        raise ValueError('Mark at least one center.')
    shape=images[keys[0]].shape
    if any(images[k].shape!=shape for k in keys):
        raise ValueError('PU training needs equally sized micrographs.')
    if min(round(n*u.GRID/diameter) for n in shape)<16:
        raise ValueError('Choose a smaller particle size for this field of view.')
    rate=expected_mass(expected_count,diameter,shape)
    loss=partial(objective,rate=rate,strength=strength,reject=reject)
    with torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=True,allow_tf32=False):
        data=teach_field.augment(images,marks,regions,masks,diameter,strokes,steps,device,seed,unlabeled=True)
        return library._fit(library.create(device),data,device,False,loss_fn=loss)


class PUEngine:
    """Cache an exact labeled state, including brush strokes and explicit rejections."""
    def __init__(self,device,expected_count):
        if type(expected_count) is not int or not 1<=expected_count<=10000:
            raise ValueError('Expected particle count must be an integer between 1 and 10,000.')
        self.device=torch.device(device)
        self.expected_count=expected_count
        self._models=OrderedDict()
        self.info={}

    def score(self,images,marks,regions,masks,field,diameter,*,strokes=()):
        start=perf_counter()
        learn=diameter*SCALE
        keys=sorted({p['field'] for p in [*marks,*regions,*strokes]})
        # TeachingSession supplies immutable planes and replaces the engine on input change.
        state=[self.expected_count,diameter,marks,regions,strokes,
               [(k,id(images[k]),id(masks.get(k))) for k in keys]]
        key=sha256(json.dumps(state,sort_keys=True,allow_nan=False).encode()).hexdigest()
        cached=key in self._models
        if cached:
            net,info=self._models[key]
            self._models.move_to_end(key)
        else:
            net,losses=fit(images,marks,regions,masks,learn,self.device,self.expected_count,strokes=strokes)
            digest=sha256()
            for w in net.state_dict().values():
                digest.update(w.detach().cpu().contiguous().numpy())
            info=dict(positives=sum(p['kind']=='positive' for p in marks),
                      negatives=sum(p['kind']=='negative' for p in marks),
                      fields=len(keys),strokes=len(strokes),regions=len(regions),
                      steps=len(losses),losses=losses,model_id=digest.hexdigest(),
                      expected_count=self.expected_count,scale_fraction=SCALE,diameter=float(diameter),
                      device=str(self.device),recipe=RECIPE,seed=u.SEED,trained=True)
            self._models[key]=net,info
            while len(self._models)>4:self._models.popitem(last=False)
        ready=perf_counter()
        a=images[field]
        with torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=True,allow_tf32=False):
            result=u._predict(net,u._image(a,learn),a.shape)
        self.info=dict(info,new_steps=0 if cached else STEPS,cache_hit=cached,
                       fit_seconds=ready-start,score_seconds=perf_counter()-ready)
        return result
