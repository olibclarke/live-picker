# SPDX-License-Identifier: AGPL-3.0-only
"""Rotation-pooled proposal descriptors for a frozen single-particle YOLO model."""
import math
import numpy as np
import torch
import torch.nn.functional as F
import teach_yolo as y

SIDE = 160
VIEWS = 6


def _grid(device):
    axis = torch.arange(SIDE, device=device, dtype=torch.float32) + .5 - SIDE/2
    v,u = torch.meshgrid(axis, axis, indexing="ij")
    a = torch.arange(VIEWS, device=device)[:, None, None] * (2*math.pi/VIEWS)
    c,s = torch.cos(a),torch.sin(a)
    return torch.stack((u*c-v*s, u*s+v*c), -1)


def _pool(maps):
    # Pool interior and perimeter separately. The average over angles will be
    # invariant to rotations by a multiple of 60 degrees apart from sampling.
    parts = []
    for z in maps:
        n = z.shape[-1]
        t = (torch.arange(n,device=z.device)+.5-n/2)*(SIDE/n/y.NETWORK_DIAMETER)
        r2 = t[:,None].square()+t.square()
        weights = torch.stack([torch.exp(-r2/.08),torch.exp(-((r2.sqrt()-.40)/.14).square())])
        weights = weights.flatten(1)
        weights = weights / weights.sum(1,keepdim=True)
        z = z.float().flatten(2)
        z = F.normalize(z,dim=1) @ weights.T
        parts.append(F.normalize(z,dim=1).flatten(1))
    return F.normalize(torch.cat(parts,1),dim=1)


@torch.inference_mode()
def encode(net, images, positions, diameter, *, batch=48):
    """Encode points of equal-sized fields in order. Each output is N x views x features."""
    if net.training or len(images)!=len(positions) or not len(images) or batch<1:
        raise ValueError("Expected an evaluation model and aligned images and point arrays")
    shape=images[0].shape
    if any(a.shape!=shape for a in images):
        raise ValueError("Group images by working shape")
    (h,w), scale = y.geometry(shape,diameter)
    device=next(net.parameters()).device
    mixed = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    frames = y._channels([y._resized(a,(h,w)) for a in images],device)
    grid = _grid(device)
    counts = [len(q) for q in positions]
    xy = np.concatenate([np.asarray(q,dtype=float).reshape(-1,2) for q in positions])
    if not np.all((xy>=0)&(xy<shape[::-1])) or not len(xy):
        raise ValueError("Provide at least one centre, all inside the images")
    # Stack fields vertically. Clamp before interpolation to avoid leakage at boundaries.
    xy = torch.as_tensor(xy*scale,device=device,dtype=torch.float32)
    offsets = torch.as_tensor(np.repeat(np.arange(len(images)),counts),device=device)
    stack = frames.permute(1,0,2,3).reshape(1,3,len(images)*h,w)
    blocks=[]
    for start in range(0,len(xy),batch):
        points=xy[start:start+batch]
        uv=grid[None]+points[:,None,None,None,:]
        uv[...,0].clamp_(.5,w-.5).mul_(2/w).sub_(1.)
        uv[...,1].clamp_(.5,h-.5).add_(offsets[start:start+batch,None,None,None]*h)
        uv[...,1].mul_(2/(len(images)*h)).sub_(1.)
        crops=F.grid_sample(stack,uv.reshape(1,-1,SIDE,2),align_corners=False,padding_mode="border")
        crops=crops.reshape(3,-1,SIDE,SIDE).permute(1,0,2,3)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=mixed):
            _,maps=y._with_features(net,crops)
        blocks.append(_pool(maps).reshape(len(points),VIEWS,-1))
    out=torch.cat(blocks).float().cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite proposal features")
    return np.split(out,np.cumsum(counts)[:-1])
