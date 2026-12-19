# SPDX-License-Identifier: AGPL-3.0-only
"""Joint YOLO11n detector. Coordinates and diameters use working image pixels.

Each image has two optional kinds of sparse Nx3 annotations (x, y, class_id).
Positive centers train the shared box and their species. Rejections apply only
to the named species. Unmarked ice has a single aggregate occupancy prior.
"""
from copy import deepcopy
import math

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
import torch.nn.functional as F

import teach_yolo as y


RECIPE = 'yolo11n-joint-1'
PREVIEW_FLOOR = .01
NAMES = ('Species 1', 'Species 2', 'Species 3', 'Species 4')
DIAMETERS = (100., 100., 50., 30.)
NC = len(NAMES)


def _geometry(diameters):
    d = np.asarray(diameters, dtype=float)
    if d.ndim != 1 or len(d) < 2 or not np.all(np.isfinite(d) & (d > 0)):
        raise ValueError('Provide one positive finite diameter per species')
    # One grid for all heads. Use the reference scale (median 75 px)
    # and keep the largest box in the stride-8 DFL range.
    scale = min(75. / np.median(d), 120. / d.max())
    return d, scale


def grid_shape(shape,scale):
    return tuple(max(2,round(k*scale)) for k in shape)


def _class_heads(model, names, seed):
    nc = len(names)
    head = model.model[-1]
    head.nc, head.no = nc, 4 * head.reg_max + nc
    model.names = dict(enumerate(names))
    model.yaml['nc'] = nc
    with y._INIT_LOCK, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for tower in head.cv3:
            out = nn.Conv2d(tower[-1].in_channels, nc, 1)
            nn.init.normal_(out.weight, std=.025)
            nn.init.constant_(out.bias, -2.5 - math.log(nc))
            tower[-1] = out
    return model


def make_empty(device, names):
    """Rebuild the detector for a numeric checkpoint without loading a .pt file."""
    if (isinstance(names, str) or not 2 <= len(names) <= 8
            or not all(isinstance(n, str) and n.strip() for n in names)
            or len(set(names)) != len(names)):
        raise ValueError('Expected two to eight distinct species names')
    model = _class_heads(y.make_empty('cpu'), names, y.SEED)
    return model.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)


def _detector(initial, device, seed, names):
    if initial is not None:
        if initial.model[-1].nc != len(names) or initial.names != dict(enumerate(names)):
            raise ValueError('Expected a joint species detector in the same class order')
        model = deepcopy(initial).requires_grad_(True)
        model.model[-1].dfl.requires_grad_(False)
    else:
        # Reuse verified COCO weights and the existing fixed DFL projection.
        model = _class_heads(y._model(y.weight_path(), 'cpu', seed), names, seed)
    return model.to(device, memory_format=torch.channels_last)


def _points(array, shape, nc):
    p = np.asarray(array, dtype=np.float64)
    if p.shape == (0,):
        return p.reshape(0, 3)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or not ((p[:, :2] >= 0) & (p[:, :2] < shape[::-1])).all()
            or not np.isin(p[:, 2], np.arange(nc)).all()):
        raise ValueError('Expected in-bounds (x, y, class_id) centers with valid integer classes')
    return p


def _crops(images, labels, masks, negatives, diameters, scale, device, seed, *,
           brushes=None, stats=None):
    n, nc = len(images), len(diameters)
    masks = [None] * n if masks is None else masks
    negatives = [()] * n if negatives is None else negatives
    if not n or not len(labels) == len(masks) == len(negatives) == n:
        raise ValueError('Provide labels, masks and rejections for the same fields')
    train, marks, kinds, junk, paint = {}, {}, {}, {}, {}
    for i, (image, pos, neg, mask) in enumerate(zip(images, labels, negatives, masks)):
        shape = grid_shape(image.shape,scale)
        train[i] = y._resized(image, shape)
        pos, neg = _points(pos, image.shape, nc), _points(neg, image.shape, nc)
        coords = np.concatenate((pos, neg))[:, :2]
        coords *= np.divide(shape[::-1], image.shape[::-1])
        # _Crops needs positive/rejected flags to initialize its draw pools.
        marks[i] = np.column_stack((coords, np.arange(len(coords)) < len(pos)))
        kinds[i] = np.concatenate((pos[:, 2], neg[:, 2] + nc)).astype(np.int64)
        if brushes and i in brushes:
            bits = brushes[i]
            if (bits.dtype != np.uint8 or bits.shape != image.shape
                    or int(bits.max()) >= (1 << nc)):
                raise ValueError('Invalid species brush on the input image grid')
            # Nearest-neighbour sampling preserves overlapping class bits.
            if bits.shape != shape:
                source = torch.from_numpy(bits)[None, None].float()
                bits = F.interpolate(source, shape, mode='nearest-exact')[0, 0].byte().numpy()
            paint[i] = bits
        if mask is None:
            continue
        if (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
                or mask.shape != image.shape):
            raise ValueError('Expected a boolean junk mask on the input image grid')
        if not mask.any():
            continue
        # Input masks are the usable CryoSPARC interiors. Preserve conservative
        # edges on downsampling and keep junk crops off manual annotations.
        if mask.shape == shape:
            inside = mask.copy()
        else:
            outside = torch.from_numpy(~mask)[None, None].float()
            inside = (F.adaptive_max_pool2d(outside, shape)[0, 0] == 0).numpy()
        if i in paint:
            inside[paint[i] != 0] = False
        for (x, v), k in zip(coords, kinds[i]):
            r = diameters[k % nc] * scale * (.60 if k < nc else 16 / y.NETWORK_DIAMETER)
            section = np.s_[max(0, math.floor(v-r)):math.ceil(v+r),
                            max(0, math.floor(x-r)):math.ceil(x+r)]
            iy, ix = np.ogrid[tuple(slice(s.start, min(s.stop, m)) for s, m in zip(section, shape))]
            inside[section][(ix+.5-x)**2 + (iy+.5-v)**2 <= r*r] = False
        if inside.any():
            junk[i] = inside
    if stats is not None:
        stats.update(junk_fields=len(junk), junk_pixels=sum(int(a.sum()) for a in junk.values()))
    crops = y._Crops(train, marks, device, seed, brush=paint, junk=junk, brush_bits=True)
    # After pool construction _Crops passes this column through unchanged.
    # -1 is padding. Rejections use the corresponding class ID plus nc.
    for i, k in kinds.items():
        crops.points[i, :len(k), 2] = torch.as_tensor(k, device=device)
    return crops, kinds


def _selections(crops, kinds, steps, seed, nc=NC, recent=None):
    """Cycle through shuffled examples per class, including scarce rejections."""
    rng = np.random.default_rng(seed)
    pools = [[] for _ in range(2 * nc)]
    for i, array in kinds.items():
        for j, k in enumerate(array):
            pools[k].append((i, j))

    def fill(rows, group):
        for start in range(0, len(rows), len(group)):
            part = rows[start:start+len(group)]
            part[:] = rng.permutation(group)[:len(part)]

    def balanced(groups, width):
        groups = [p for p in groups if p]
        order = np.empty((steps * width, 2), dtype=np.int64)
        for k, group in enumerate(groups):
            rows = order[k::len(groups)]
            # A sparse correction should not disappear into hundreds of
            # imported examples. Alternate new and replay tiles in its class.
            focus = [p for p in group if p in recent] if recent else []
            if focus and len(focus) < len(group):
                fill(rows[::2], focus)
                rows = rows[1::2]
            fill(rows, group)
        return order.reshape(steps, width, 2)

    # The common sampler overwrites slots -2 (brush) and -3 (junk) when
    # present. Leave room for both and at least one explicit rejection.
    brush, junk = crops.paint_points is not None, crops.junk_points is not None
    negatives = (1 if brush else 2) if any(pools[nc:]) else 0
    crops.neg = crops.neg[:0]
    slots = np.ones(y.BATCH, dtype=bool)
    if brush:
        slots[-2] = False
    if junk:
        slots[-3] = False
    if negatives:
        slots[-negatives:] = False
    positive = balanced(pools[:nc], slots.sum())
    order = np.repeat(positive[:, :1], y.BATCH, axis=1)
    order[:, slots] = positive
    if negatives:
        order[:, -negatives:] = balanced(pools[nc:], negatives)
    return torch.as_tensor(order, device=crops.device)


def _assignment(anchors, xy, kinds, scales, classes, has_rejections):
    """Nearest positive in units of the respective diameter at this zoom."""
    nc = len(classes)
    best, idx = None, None
    rejected = torch.zeros((*xy.shape[:1], len(anchors), nc), device=xy.device, dtype=torch.bool)
    for j in range(0, xy.shape[1], 128):
        k = kinds[:, None, j:j+128]
        d2 = (anchors[:, None] - xy[:, None, j:j+128]).square().sum(-1)
        d2 /= scales[:, None, j:j+128].square()
        dist, ids = d2.masked_fill((k < 0) | (k >= nc), 1e8).min(2)
        if best is None:
            best, idx = dist, ids
        else:
            idx = torch.where(dist < best, ids + j, idx)
            best = torch.minimum(best, dist)
        if has_rejections:
            near = (d2 < 16**2) & (k >= nc)
            for c in range(nc):
                rejected[..., c] |= (near & (k == nc+c)).any(2)
    onehot = kinds.gather(1, idx)[..., None] == classes
    return best, idx, onehot, rejected


def _balanced_mean(loss, weight, onehot):
    """Equal total weight per represented species, independent of box area."""
    by_class = weight[..., None] * onehot
    mass = by_class.sum((0, 1))
    means = (loss[..., None] * by_class).sum((0, 1)) / mass.clamp_min(1e-6)
    return means.sum() / (mass > 0).sum().clamp_min(1)


def _loss(raw, anchors, stride, xy, kinds, valid, side, paint, junk, *,
          diameters, classes, has_rejections, reject_weight):
    output = torch.cat([a.flatten(2) for a in raw], 2).float().transpose(1, 2)
    z = output[..., 64:]
    kinds = kinds.long()
    scales = diameters[kinds.remainder(len(classes))] / y.NETWORK_DIAMETER * (side[:, None] / y.BOX)
    d2, idx, onehot, rejected = _assignment(anchors, xy, kinds, scales, classes, has_rejections)
    known = valid & (d2 < 32**2)
    if paint is not None:
        rejected |= (paint[..., None] & (1 << classes)) != 0
    rejected &= valid[..., None] & ~(onehot & (d2[..., None] < 16**2))
    weak = torch.zeros_like(valid)
    if junk is not None:
        weak = valid & junk & (d2 > y.JUNK_GUARD**2) & ~rejected.any(-1)
    unknown = valid & ~known & ~weak
    # One assigned box per anchor. Ensure a sub-stride particle can still
    # yield a strong center response on the finest grid.
    scale = scales.gather(1, idx)
    sigma = 7.5 * scale.clamp_min(.65) / scale
    target = known * torch.exp(-d2 / (2 * sigma.square())) * (8. / stride).sqrt()
    bce = F.binary_cross_entropy_with_logits(z, target[..., None] * onehot, reduction='none')
    cls = _balanced_mean(bce.sum(-1), known * (1 + 4*target), onehot)
    background = F.softplus(z)
    count = rejected.sum().clamp_min(1)
    reject = (background * rejected).sum() / count
    junk_loss = (background.sum(-1) * weak).sum() / torch.maximum(weak.sum(), count)

    # The foreground prior constrains the union of classes only. Applying the
    # single-particle prior four times would force detections of rare species.
    rate = (y.CENTER_MASS * sum((8/s)**.5 / s**2 for s in y.STRIDES)
            / sum(1/s**2 for s in y.STRIDES))
    union = 1 - (1 - z.sigmoid().masked_fill(rejected, 0)).prod(-1)
    mass = ((union * unknown).sum() + target.sum()) / (valid & ~weak).sum().clamp_min(1)
    p = mass.clamp(1e-6, 1-1e-6)
    pu = rate * (math.log(rate) - p.log()) + (1-rate) * (math.log1p(-rate) - torch.log1p(-p))

    # DFL and decoded center residual share exactly one species-sized target.
    center = xy.gather(1, idx[..., None].expand(-1, -1, 2))
    delta = center - anchors
    goal = (.5 * y.BOX * scale[..., None] + torch.cat((-delta, delta), -1)) / stride[:, None]
    goal = goal.clamp(0, 14.999)
    logits = output[..., :64].reshape(*target.shape, 4, 16).log_softmax(-1)
    lo = goal.long()
    lower = logits.gather(-1, lo.unsqueeze(-1)).squeeze(-1)
    upper = logits.gather(-1, (lo+1).unsqueeze(-1)).squeeze(-1)
    edge = -torch.lerp(lower, upper, goal-lo).mean(-1)
    offsets = (logits.exp() * torch.arange(16, device=z.device)).sum(-1)
    shift = .5 * stride[:, None] * (offsets[..., 2:] - offsets[..., :2])
    loc = F.smooth_l1_loss(shift / 8, delta / 8, reduction='none').mean(-1)
    box = _balanced_mean(.35*edge + .45*loc, target * (d2 < 18**2), onehot)
    return cls + box + (.10/rate)*pu + reject_weight*reject + y.JUNK_WEIGHT*junk_loss


def fit(images, labels, masks, *, diameters=DIAMETERS, names=NAMES, negatives=None, initial=None,
        seed=471, steps=300, device='cuda', brushes=None, stats=None, recent=None, preview=None):
    """Fit a joint detector. For a correction, pass initial and replay the labels."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError('Choose a positive number of steps')
    d, scale = _geometry(diameters)
    nc = len(d)
    if (isinstance(names, str) or len(names) != nc
            or not all(isinstance(name, str) and name.strip() for name in names)
            or len(set(names)) != nc):
        raise ValueError('Provide one distinct class name per diameter')
    device = torch.device(device)
    if len(images):
        y.check_grid([grid_shape(image.shape,scale) for image in images],device,training=True)
    crops, kinds = _crops(images, labels, masks, negatives, d, scale, device, seed,
                          brushes=brushes, stats=stats)
    has_rejections = bool(len(crops.neg))
    draws = _selections(crops, kinds, steps, seed, nc, recent)
    net = _detector(initial, device, seed, names).train()
    anchors, stride = y._anchors(device)
    loss_args = dict(diameters=anchors.new_tensor(d * scale), classes=torch.arange(nc, device=device),
                     has_rejections=has_rejections, reject_weight=.5 if initial is not None else .25)
    opt = torch.optim.AdamW(y._step_groups(net), weight_decay=.0005, fused=device.type == 'cuda')
    if initial is not None:
        for layer in net.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        for group in opt.param_groups:
            group['peak'] *= .05
    mixed = y.native_bf16(device)
    history = []
    for i in range(steps):
        factor = min(1., (i+1)/8) * (.55 + .45*math.cos(math.pi*i/steps))
        for group in opt.param_groups:
            group['lr'] = group['peak'] * factor
        tile, *targets = crops.draw(anchors, selections=draws[i])
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
            raw = net(tile.contiguous(memory_format=torch.channels_last))
        loss = _loss(raw, anchors, stride, *targets, **loss_args)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        opt.step()
        history.append(loss.detach())
        if preview is not None:
            preview(net, i+1)
    if not torch.stack(history).isfinite().all():
        raise ValueError('Nonfinite joint YOLO fit')
    if stats is not None:
        stats.update(loss=float(history[-1]))
    net.zero_grad(set_to_none=True)
    return net.eval().requires_grad_(False)


def _nms(rows, spacing):
    """Greedy center NMS with native score ties; low cutoffs can yield 50k anchors."""
    if not len(rows):
        return rows
    rows = rows[np.argsort(-rows[:, 2], kind='stable')]
    tree = cKDTree(rows[:, :2])
    active = np.ones(len(rows), dtype=bool)
    keep = []
    radius = np.nextafter(float(spacing), 0.)
    for i in range(len(rows)):
        if active[i]:
            keep.append(i)
            active[tree.query_ball_point(rows[i, :2], radius)] = False
    return rows[keep]


def _gap_peaks(rows, selected, d, cutoff, target):
    """Compare each peak to same-anchor evidence and independently localized rivals.

    Other classes' peak lists always extend to the preview floor. A higher export
    cutoff may remove target proposals, but can never hide a competing species.
    """
    peaks = [np.empty((0, 4), dtype=float) for _ in d]
    trees = {}
    columns = {k: col for col, k in enumerate(selected, 2)}
    # A sparse target may have no proposals. Check it before doing NMS on
    # the other channels, especially on large production runs.
    order = selected if target is None else [target, *(k for k in selected if k != target)]
    for k in order:
        col = columns[k]
        # In the selected export path only the target needs a runner-up score.
        compare = target is None or k == target
        floor = cutoff if k == target else PREVIEW_FLOOR
        candidates = rows[rows[:, col].astype(float) >= floor]
        if not len(candidates):
            if k == target:
                return peaks[k]
            continue
        xyz = candidates[:, [0, 1, col]]
        if compare:
            # Keep even sub-floor scores from the same anchor. The runner
            # may have been suppressed independently in its own species.
            other = [j for j in range(2, rows.shape[1]) if j != col]
            rival = candidates[:, other].max(axis=1, initial=0.)
            xyz = np.column_stack((xyz, rival))
        kept = _nms(xyz, .4 * d[k])
        peaks[k] = kept.astype(float, copy=False)
        trees[k] = cKDTree(kept[:, :2])

    # Local peaks can shift slightly between species. Join sparse neighbours
    # after class-specific NMS, regardless of visibility or per-class cutoffs.
    # Each side receives the largest rival, including exact score ties.
    for i, k in enumerate(selected):
        if k not in trees:
            continue
        for j in selected[i+1:]:
            if j not in trees or (target is not None and target not in (k, j)):
                continue
            radius = .4 * min(d[k], d[j])
            pairs = trees[k].sparse_distance_matrix(trees[j], radius, output_type='ndarray')
            if target is None or target == k:
                np.maximum.at(peaks[k][:, 3], pairs['i'], peaks[j][pairs['j'], 2])
            if target is None or target == j:
                np.maximum.at(peaks[j][:, 3], pairs['j'], peaks[k][pairs['i'], 2])

    targets = selected if target is None else (target,)
    for k in targets:
        a = peaks[k]
        a[:, 3] = a[:, 2] - a[:, 3]
        if cutoff > PREVIEW_FLOOR and target is None:
            peaks[k] = a[a[:, 2] >= cutoff]
    return peaks if target is None else peaks[target]


@torch.inference_mode()
def predict(net, image, diameters=DIAMETERS, min_score=PREVIEW_FLOOR, *,
            selected_species=None, gap_species=None):
    """Return x,y,score rows, or add score_gap for the supplied trained species.

    With selected_species, only that species' array is returned. Otherwise
    the list order matches the detector channels, including any empty ones.
    """
    d, scale = _geometry(diameters)
    nc = len(d)
    if selected_species is not None and (
            type(selected_species) is not int or not 0 <= selected_species < nc):
        raise ValueError('Select a species from this model')
    selected = range(nc) if selected_species is None else (selected_species,)
    if gap_species is not None:
        ids = tuple(gap_species)
        if (not ids or any(type(k) is not int or not 0 <= k < nc for k in ids)
                or len(set(ids)) != len(ids)
                or (selected_species is not None and selected_species not in ids)):
            raise ValueError('Select trained species from this detector.')
        if min_score < PREVIEW_FLOOR:
            raise ValueError('Score gaps require a cutoff of at least 0.01.')
        selected = sorted(ids)
    columns = [0, 1, *(4 + k for k in selected)]
    if not 0 <= min_score <= 1:
        raise ValueError('Expected a score threshold in [0, 1]')
    h, w = shape = grid_shape(image.shape,scale)
    source = y._resized(image, shape)
    device = next(net.parameters()).device
    channels = y._channels([source], device)[0]
    side = y.SIDE
    if min(shape) < side:
        channels = F.pad(channels, (0, max(0, side-w), 0, max(0, side-h)), mode='replicate')
    windows = [(x, v, x0, y0, x1, y1) for v, y0, y1 in y._windows(h)
               for x, x0, x1 in y._windows(w)]
    parts = []
    for start in range(0, len(windows), 24):
        group = windows[start:start+24]
        batch = torch.stack([channels[:, v:v+side, x:x+side] for x, v, *_ in group])
        raw = net(batch.contiguous(memory_format=torch.channels_last))[0]
        if raw.shape[1] != 4 + nc:
            raise ValueError('Expected one joint detector score per species diameter')
        decoded = raw[:, columns].transpose(1, 2).float().cpu().numpy()
        if not np.isfinite(decoded).all():
            raise ValueError('Nonfinite joint YOLO prediction')
        for rows, (x, v, x0, y0, x1, y1) in zip(decoded, group):
            rows[:, :2] += (x, v)
            a, b = rows[:, 0], rows[:, 1]
            parts.append(rows[(a >= x0) & (a < x1) & (b >= y0) & (b < y1)])
    all_rows = np.concatenate(parts)
    all_rows[:, :2] *= np.divide(image.shape[::-1], (w, h))
    all_rows[:, :2] = all_rows[:, :2].clip(.5, np.array(image.shape[::-1]) - .5)
    if gap_species is not None:
        return _gap_peaks(all_rows, selected, d, min_score, selected_species)
    results = [_nms(all_rows[all_rows[:, col].astype(float) >= min_score][:, [0, 1, col]],
                    .4 * d[k]) for col, k in enumerate(selected, 2)]
    return results if selected_species is None else results[0]
