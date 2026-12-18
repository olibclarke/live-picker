# SPDX-License-Identifier: AGPL-3.0-only
"""Shared coordinate, preprocessing and review functions."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F

from model import Picker, ROOT, STRIDE, OFFSET, load, save

SCORE = .70
MATCH_A = 125.
SPACING_A = 300.
SIGMA_A = 57.
SUPPORT_A = 280.
STEPS = 320
SEED = 418


def read_json(path):
    return json.loads(path.read_text())


def normalize(a, scale=None):
    mid = np.median(a)
    if scale is None:
        scale = np.median(np.abs(a - mid)) * 1.4826
    return (a - mid) / max(float(scale), 1e-6)


def binned_input(a):
    """Pad the last row by replication. Keep the model input separate from JPEG display."""
    x = np.pad(a, ((0, -len(a) % STRIDE), (0, -a.shape[1] % STRIDE)), mode="edge")
    x = x.reshape(len(x)//4, 4, x.shape[1]//4, 4).mean((1, 3))
    # Normalize per micrograph to tolerate changes in dose/contrast.
    x = gaussian_filter(x, .58) - gaussian_filter(x, 8.75)
    return torch.from_numpy((-normalize(x)).clip(-4, 4))[None, None]


def display(a, out, idx):
    mid = gaussian_filter(a, 35.)
    for name, image in (("raw", a), ("low", gaussian_filter(a, 2.2))):
        frame = (128 + 37 * normalize(image-mid)).clip(0, 255).astype(np.uint8)
        Image.fromarray(frame).save(out/f"{idx}-{name}.jpg", quality=94)


def training_arrays(data, device, index=0):
    """Load only the requested training field, centres and native junk interior."""
    pix = read_json(data/"fields.json")[index]["psize_A"]
    refs = read_json(data/f"refs{index}.json")
    a = np.load(data/f"image{index}.npy", allow_pickle=False)
    mask_path = data/"weak.npy" if index == 0 and (data/"weak.npy").exists() else data/f"weak{index}.npy"
    weak = np.load(mask_path, allow_pickle=False)
    if weak.shape != a.shape or weak.dtype != np.bool_:
        raise ValueError("Junk interior must be a boolean mask matching the binned training image")
    return binned_input(a).to(device), centre_supervision(weak, refs, pix, device)


def centre_supervision(weak, refs, pix, device="cpu"):
    """Build just the requested centres' support. Unmarked areas stay unknown."""
    if weak.ndim != 2 or weak.dtype != np.bool_ or not np.isfinite(pix) or pix <= 0:
        raise ValueError("Expected a boolean junk mask interior and positive pixel size")
    h, w = ((n+STRIDE-1)//STRIDE for n in weak.shape)
    negative = np.pad(weak, ((0, h*STRIDE-len(weak)), (0, w*STRIDE-weak.shape[1])))
    negative = negative.reshape(h, STRIDE, w, STRIDE).all((1, 3))
    if not negative.any():
        raise ValueError("No junk mask negatives on the loss grid")
    y, u = np.mgrid[:h,:w].astype(np.float32) * STRIDE + OFFSET
    distance = np.full((h,w), np.inf, np.float32)
    for ref in refs:
        distance = np.minimum(distance, np.hypot(u-ref["x"], y-ref["y"]) * pix)
    positive = distance <= SUPPORT_A
    if (negative & positive).any():
        raise ValueError("Junk negative overlaps a positive neighbourhood")
    target = np.where(positive, np.exp(-.5*(distance / SIGMA_A)**2), 0.)
    # All other pixels are unlabelled. No isolation target is implied by a selected pick.
    return torch.as_tensor(np.stack((target, positive, negative))[None],
                           device=device, dtype=torch.float32)


def warp(grid, angle, dx, dy):
    # Same physical transform for heatmap, masks and image at different resolution.
    c, s = math.cos(angle), math.sin(angle)
    u, v = grid
    return torch.stack((c*u - s*v + dx, s*u + c*v + dy), -1)[None]


def coordinates(h, w, device):
    v, u = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return (u.float()+.5-w/2)/w*2, (v.float()+.5-h/2)/w*2


def train(folder, out, device="cpu", steps=STEPS, use_mask=True, *, seed=SEED, augmentation=None,
          training_set=None, protect_sparse=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if training_set is None:
        training_set = {0:training_arrays(folder, device)}
    if not training_set or (augmentation and list(training_set) != [0]):
        raise ValueError("Expected a training set, with field 1 alone for augmentation trials")
    image, labels = next(iter(training_set.values()))
    schedule = np.random.default_rng([seed,104])
    indices = list(training_set)
    order = []
    while len(order) < steps:
        order.extend(schedule.permutation(indices).tolist())
    if augmentation:
        if not use_mask:
            raise ValueError("Augmentation comparisons need a common mask baseline")
        augmentation.prepare(folder, image, labels, seed)
    model = Picker().to(device, memory_format=torch.channels_last)
    # No observed isolation labels. Keep this channel inactive until supervised.
    with torch.no_grad():
        model.head.weight[1].zero_()
        model.head.bias[1].zero_()
    opt = torch.optim.AdamW(model.parameters(), lr=.0025)
    h, w = labels.shape[-2:]
    grids = [coordinates(h*factor, w*factor, device) for factor in (2, 1)]
    aspect = torch.tensor([1., w/h], device=device)
    start = perf_counter()
    for i in range(steps):
        angle = rng.uniform(-np.pi, np.pi)
        dx, dy = rng.uniform(-.12, .12, 2)
        ig, tg = (warp(g, angle, dx, dy) * aspect for g in grids)
        image, labels = training_set[order[i]]
        source, supervision = augmentation.example(i, image, labels) if augmentation else (image, labels)
        x = F.grid_sample(source, ig, padding_mode="reflection", align_corners=False)
        t, pos, neg = F.grid_sample(supervision, tg, align_corners=False)[0]
        # Exclude rotated-out regions and mixed mask boundaries from the loss.
        if i % 2:
            x = x.flip(-1)
            t, pos, neg = t.flip(-1), pos.flip(-1), neg.flip(-1)
        if protect_sparse:
            # A rotated rectangular field can lose every clicked centre, even
            # with mask negatives still in frame. Restore the original pair
            # without synchronizing a device scalar back to the host.
            has_centres = supervision[0,1].amax() > 0
            lost = torch.where(has_centres, ((pos>.999)&(t>.25)).sum()==0, neg.amax()<=.999)
            x = torch.where(lost,source,x)
            t,pos,neg = (torch.where(lost,supervision[0,k],v) for k,v in enumerate((t,pos,neg)))
        x = x * float(rng.uniform(.85, 1.15)) + .06 * torch.randn_like(x)
        wgt = (pos > .999).float() * (1 + 3*t)
        if use_mask:
            wgt = wgt + .35 * (neg > .999).float()
        opt.zero_grad(set_to_none=True)
        logits = model(x)[0,0]
        error = (F.binary_cross_entropy_with_logits(logits, t, reduction="none") * wgt).sum()
        mass = wgt.sum()
        if augmentation and augmentation.junk:
            extra_error, extra_mass = augmentation.negative_loss(model, i)
            error = error + extra_error
            mass = mass + extra_mass
        loss = error/mass.clamp_min(1e-8)
        loss.backward()
        opt.step()
        if i+1 in (steps//2, 4*steps//5):
            opt.param_groups[0]["lr"] *= .35
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    save(model.eval(), out)
    report = dict(train_s=perf_counter()-start,steps=steps, device=device, seed=seed,
                          torch=torch.__version__, loss=float(loss.detach()),
                          positive_support=int(torch.stack([a[0,1].sum() for _,a in training_set.values()]).sum()),
                          mask_negative_cells=int(torch.stack([a[0,2].sum() for _,a in training_set.values()]).sum()) if use_mask else 0,
                          trained_on=",".join(f"image{k}.npy" for k in indices),
                          weights=hashlib.sha256(out.read_bytes()).hexdigest())
    if augmentation:
        report["augmentation"] = augmentation.report()
    print(json.dumps(report), flush=True)
    return report


def suppress(batch, pix, floor):
    """Exact greedy suppression. Only adjacent cells can hold a blocking point."""
    radius = SPACING_A/pix
    radius2 = radius**2
    side = math.ceil(radius)
    occupied = {}
    selected = []
    for x,y,score in batch:
        if score < floor:
            break
        x,y = int(x),int(y)
        u,v = x//side,y//side
        if any((x-a)**2+(y-b)**2 < radius2
               for i in (u-1,u,u+1) for j in (v-1,v,v+1)
               for a,b in occupied.get((i,j),())):
            continue
        occupied.setdefault((u,v),[]).append((x,y))
        selected.append(dict(x=x,y=y,score=score,isolation=None,label=None))
    return selected


def peaks(scores, pix, floor=SCORE, *, limit=512):
    """Spatial maxima, local centroid refinement and physical-distance suppression."""
    center = scores[..., 0].contiguous()
    local = F.max_pool2d(center[:, None], 5, 1, 2)[:, 0]
    rows, cols = center.shape[-2:]
    values, ids = center.masked_fill(center != local, -torch.inf).flatten(1).topk(min(limit, rows*cols))
    row, col = ids//cols, ids%cols
    dy, dx = torch.meshgrid(*[torch.arange(-1, 2, device=center.device)]*2, indexing="ij")
    offsets = (dy*(cols+2)+dx).ravel()
    padded = F.pad(center, (1,1,1,1), value=-torch.inf).flatten(1)
    indices = ((row+1)*(cols+2) + col+1)[...,None] + offsets
    mass = padded.gather(1, indices.flatten(1)).view_as(indices).sigmoid()
    delta = mass @ torch.stack((dx.ravel(), dy.ravel()), 1).float() / mass.sum(-1,keepdim=True).clamp_min(1e-8)
    xy = ((torch.stack((col, row), -1) + delta) * STRIDE + OFFSET).round()
    compact = torch.cat([xy, values.sigmoid()[...,None]], -1).cpu().tolist()
    return [suppress(batch,pix,floor) for batch in compact]
