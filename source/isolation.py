# SPDX-License-Identifier: AGPL-3.0-only
"""Isolation on cached encoder features. No centre gradients or background labels.

A logistic readout over the same local features as the 1x1 isolation channel
plus azimuthally pooled neighbouring features. All distances are in units of
the 500 Å pilot diameter, via pix = actual Å/px * 500 / specimen diameter.
"""
import numpy as np
import torch
from torch.nn import functional as F

from model import OFFSET, STRIDE, CHANNELS

CROP = 88
RINGS = (310., 445.)
DIRECTIONS = 32


def features(encoded, xy, pix):
    """Sample [batch, n, 2] coordinates in picker pixels, bilinear with border clamping."""
    if xy.ndim != 3 or xy.shape[2] != 2 or len(encoded) != len(xy):
        raise ValueError("Expected xy pairs for each image")
    xy = xy.to(encoded)
    phi = torch.arange(DIRECTIONS, device=encoded.device)* (2*np.pi/DIRECTIONS)
    directions = torch.stack([phi.cos(),phi.sin()],1)
    offsets = torch.cat([directions[:1]*0]+[directions*(r/pix) for r in RINGS])
    size = xy.new_tensor(encoded.shape[-2:][::-1])
    grid = ((xy[:,:,None]+offsets-OFFSET)/STRIDE+.5)*(2/size)-1
    block = F.grid_sample(encoded, grid, padding_mode='border', align_corners=False)
    block = block.permute(0,2,3,1)
    local = block[:,:,0]
    rings = block[:,:,1:].unflatten(2,(len(RINGS),DIRECTIONS))
    return torch.cat([local,rings.mean(3).flatten(2),rings.amax(3).flatten(2)],-1)


class OverlapEnsemble:
    """Frozen heads and ring readouts for existing overlap models."""
    def __init__(self,folder,device='cpu'):
        from model import load
        self.models=[]
        for i in range(418,423):
            model=load(folder/f'head-{i}.npz',device).to(memory_format=torch.channels_last)
            with np.load(folder/f'context-{i}.npz',allow_pickle=False) as data:
                w=data['weight'].copy()
            if w.shape!=(CHANNELS*(1+2*len(RINGS))+1,) or not np.isfinite(w).all():
                raise ValueError('Invalid overlap readout')
            self.models.append((model,torch.from_numpy(w).to(device)))
        self.device=device

    @torch.inference_mode()
    def __call__(self,images,fields,pixel):
        if len(images)!=len(fields):
            raise ValueError('One coordinate list per image is required')
        n=max(map(len,fields),default=0)
        if not n:
            return
        xy=np.zeros((len(fields),n,2),np.float32)
        for i,points in enumerate(fields):
            if points:
                xy[i,:len(points)]=[(p['x'],p['y']) for p in points]
        x=images.to(self.device,memory_format=torch.channels_last)
        xy=torch.from_numpy(xy).to(self.device)
        scores=[]
        for model,w in self.models:
            encoded=model.encoder(x)
            # Bound temporary ring features even on very dense micrographs.
            signals=[features(encoded,chunk,pixel)@w[:-1]+w[-1] for chunk in xy.split(256,1)]
            scores.append((-torch.cat(signals,1)).sigmoid())
        predictions=torch.stack(scores).mean(0).cpu().numpy()
        if not np.isfinite(predictions).all():
            raise ValueError('Non-finite isolation inference')
        for field,values in zip(fields,predictions):
            for p,v in zip(field,values):
                p['overlap']=float(v)
