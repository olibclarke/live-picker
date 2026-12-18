# SPDX-License-Identifier: AGPL-3.0-only
"""Similarity of proposed centres to selected positive examples on a frozen grid.

No training, peak detection, score threshold, labels or references are accessed.
Candidates should already be ordered by the original picker score for tie breaks.
"""
import math

import torch
from torch.nn import functional as F

from model import STRIDE


def describe(ft, points, px, diameter, dims, mean, scale):
    """Return one float descriptor per point on a single [1,H,W,C] feature grid.

    Input XY positions are in Å from the detector corner. For a picker pixel
    coordinate (x,y), use ((x+.5)*px,(y+.5)*px) with the actual binned Å/pixel.
    dims are the concatenated stage widths, e.g. [192,384,768] for DINOv3.
    Pass raw features and the training-field scaler for the benchmark protocol.
    For an already clipped cache use 0. and 1. as an approximation. Interpolation
    before clipping and interpolation after clipping can differ near outliers.
    """
    if (ft.ndim!=4 or ft.shape[0]!=1 or min(ft.shape)<=0 or not ft.is_floating_point()
            or not dims or min(dims)<=0 or sum(dims)!=ft.shape[-1]
            or any(not math.isfinite(v) or v<=0 for v in (px,diameter))):
        raise ValueError("Expected a single aligned feature grid and valid stage widths and sampling")
    if not torch.is_tensor(scale) and (not math.isfinite(scale) or scale<=0):
        raise ValueError("Expected positive feature scales")
    if not len(points):
        return ft.new_empty((0,2*ft.shape[-1]))
    h,w = ft.shape[1:3]
    offsets = [(0.,0.)]+[(math.cos(i*math.pi/4),math.sin(i*math.pi/4)) for i in range(8)]
    xy = torch.as_tensor(points,dtype=ft.dtype,device=ft.device)
    if xy.shape!=(len(points),2):
        raise ValueError("Expected a list of XY point pairs")
    xy = xy[:,None,:]+ft.new_tensor(offsets)*(.25*diameter)
    grid = 2*xy/(ft.new_tensor([w,h])*STRIDE*px)-1
    feat = F.grid_sample(ft.permute(0,3,1,2),grid[None],align_corners=False,padding_mode="border")
    feat = ((feat[0].permute(1,2,0)-mean)/scale).clamp_(-5,5)
    vectors = []
    for layer in feat.split(dims,-1):
        vectors.extend((F.normalize(layer[:,0],dim=1), F.normalize(layer[:,1:].mean(1),dim=1)))
    return torch.cat(vectors,1)/math.sqrt(len(vectors))


def cosine(test, prototypes):
    """Best mean stage/region cosine against [P,C] or [P,views,C] descriptors.

    Each input must come from describe with the same stage layout and scaler.
    A zero component contributes zero. Values are similarities in [-1,1].
    """
    if (test.ndim!=2 or prototypes.ndim not in (2,3) or not prototypes.numel()
            or test.shape[-1]!=prototypes.shape[-1]):
        raise ValueError("Expected matching descriptor widths and at least one positive example")
    return (test@prototypes.reshape(-1,prototypes.shape[-1]).T).amax(1)


def rank(test, prototypes):
    """Descending similarity indices, preserving source order for exact ties."""
    return torch.argsort(cosine(test,prototypes),descending=True,stable=True)
