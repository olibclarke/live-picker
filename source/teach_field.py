# SPDX-License-Identifier: AGPL-3.0-only
"""Experimental all-label fits for the live centre U-Net, isolated from serving."""
import math
import numpy as np
import torch
import torch.nn.functional as F
import teach_unet as u


def augment(images,marks,regions,masks,diameter,strokes,steps,device,seed,prior=0.,batch=4,*,unlabeled=False):
    """Balanced whole-field augmentation with a different view at every optimization step."""
    keys=sorted({v['field'] for v in [*marks,*regions,*strokes]})
    if not keys or not any(v['kind']=='positive' for v in marks):
        raise ValueError('Mark at least one centre')
    b=min(batch,len(keys))
    views=[]; labels=[]
    for key in keys:
        ms=[r for r in marks if r['field']==key]
        rs=[r for r in regions if r['field']==key]
        paths=[r for r in strokes if r['field']==key]
        image=images[key]
        brush=u.painted_pixels(image.shape,paths,ms,diameter) if paths else None
        t,_=u.targets(image.shape,ms,rs,masks.get(key),diameter,brush)
        if unlabeled:
            if prior:
                raise ValueError('Choose either unlabeled pixels or fixed background weights')
            # Zero is reserved for out-of-field augmentation padding. This
            # sentinel is sampled with nearest interpolation, just like labels.
            t[1,t[1]==0]=-1.
        elif prior:t[1,t[1]==0]=prior
        labels.append(torch.from_numpy(t))
        views.append(u._image(image,diameter)[0])
    x=torch.stack(views).to(device)
    tw=torch.stack(labels).to(device)
    _,_,h,w=x.shape
    hp,wp=h+(-h)%4,w+(-w)%4
    rng=np.random.default_rng(seed)
    # A different view per field. Clamp the number of concurrent fields.
    order=np.concatenate([rng.permutation(len(keys)) for _ in range(math.ceil(steps*b/len(keys)))])[:steps*b]
    n=len(order)
    angle=rng.uniform(-math.pi,math.pi,n)
    flip=rng.choice([-1.,1.],n)
    zoom=rng.uniform(.91,1.09,n)
    c,s=np.cos(angle)*zoom,np.sin(angle)*zoom
    tx,ty=rng.uniform(-.075,.075,(2,n))
    mat=np.stack([c*wp/w,-s*flip*hp/w,tx,s*wp/h,c*flip*hp/h,ty],1).reshape(-1,2,3)
    grid=F.affine_grid(torch.tensor(mat,dtype=torch.float32,device=device),(n,1,hp,wp),align_corners=False)
    dest=torch.empty((n,3,hp,wp),device=device)
    # No spatial replication of a full-resolution label field per training step.
    for i,_ in enumerate(keys):
        ids=torch.tensor(np.flatnonzero(order==i),device=device)
        g=grid.index_select(0,ids)
        augmented=F.grid_sample(x[i:i+1].expand(len(ids),-1,-1,-1),g,align_corners=False,padding_mode='reflection')
        target=F.grid_sample(tw[i:i+1].expand(len(ids),-1,-1,-1),g,mode='nearest',align_corners=False)
        dest.index_copy_(0,ids,torch.cat((augmented,target),1))
    dest[:,:1].mul_(torch.tensor(rng.uniform(.78,1.22,(n,1,1,1)),dtype=torch.float32,device=device))
    gen=torch.Generator(device=device).manual_seed(seed)
    dest[:,:1].add_(torch.randn((n,1,hp,wp),device=device,generator=gen),alpha=.09)
    return dest.view(steps,b,3,hp,wp)


def fit(images,marks,regions,masks,diameter,device,*,strokes=(),steps=96,seed=19031,prior=0.,batch=4,library=u):
    with torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=True,allow_tf32=False):
        a=augment(images,marks,regions,masks,diameter,strokes,steps,device,seed,prior=prior,batch=batch)
        return library._fit(library.create(device),a,device,False)
