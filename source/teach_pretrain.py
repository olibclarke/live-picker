# SPDX-License-Identifier: AGPL-3.0-only
"""Fit a reusable particle detector from a single pass over labelled fields."""
import math

import numpy as np
import torch

import gpu_scheduler
import teach_yolo as y


# Budgets apply to the 72 px/particle grid. A chunk of float32 three-band
# images plus masks takes at most 512 MiB, independent of the dataset size.
MAX_PIXELS = 32 * 1024**2
MAX_FIELDS = 32
STEPS_PER_SLOT = 8


def _chunks(fields, diameter):
    """Resize each input immediately, with no raw image cache or gallery."""
    train, labels, junk = {}, {}, {}
    pixels = 0
    for image, xy, mask in fields:
        if not isinstance(image, np.ndarray) or image.ndim != 2 or min(image.shape) < 2:
            raise ValueError('Expected a two-dimensional micrograph')
        size = math.prod(y.geometry(image.shape, diameter)[0])
        if size > MAX_PIXELS:
            raise ValueError('One micrograph exceeds the YOLO working grid budget. Check the particle diameter and pixel size.')
        if train and (len(train) >= MAX_FIELDS or pixels + size > MAX_PIXELS):
            yield train, labels, junk
            train, labels, junk = {}, {}, {}
            pixels = 0
        points = np.asarray(xy, dtype=float)
        if (points.ndim != 2 or not len(points) or points.shape[1] != 2
                or not ((points >= 0) & (points < image.shape[::-1])).all()):
            raise ValueError('Each pretraining micrograph needs positive centres within the image')
        if mask is not None and (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
                                 or mask.shape != image.shape):
            raise ValueError('Expected a boolean junk mask on the working micrograph grid')
        key = len(train)
        marks = [dict(field=key, x=x, y=v, kind='positive') for x, v in points]
        prepared = y._prepare({key: image}, marks, (), diameter)
        train.update(prepared[0])
        labels.update(prepared[1])
        if mask is not None and mask.any():
            junk.update(y._junk_interiors(*prepared, {key: mask}))
        pixels += size
    if train:
        yield train, labels, junk


def _selections(crops, steps):
    """Use every positive once before drawing additional random crops."""
    n = len(crops.pos)
    width = y.BATCH - int(crops.junk_points is not None)
    options = dict(device=crops.device, generator=crops.rng)
    order = torch.cat((torch.randperm(n, **options),
                       torch.randint(n, (width * steps - n,), **options)))
    rows = crops.pos[order].view(steps, width, 2)
    if width < y.BATCH:
        # _Crops.draw replaces the third-last centre with a junk interior.
        rows = torch.cat((rows[:, :-2], rows[:, :1], rows[:, -2:]), dim=1)
    return rows


def fit(fields, diameter_px, device, progress, *, total_fields, total_positives=None, seed=None,
        skipped_counts=None):
    """Train one model and optimizer across bounded chunks.

    fields yields (image, xy_centres, optional_junk_mask) in working pixels.
    Pass the micrographs in shuffled order to mix acquisition conditions.
    progress(completed_fields, completed_centres, steps) can raise to stop.
    skipped_counts() reports confirmed unusable fields and their centres as
    the stream is read. Every other planned field and centre must be present.
    """
    if total_fields < 1 or (total_positives is not None and total_positives < total_fields):
        raise ValueError('Pretraining needs at least one positive per micrograph')

    def expected():
        skipped, removed = skipped_counts() if skipped_counts else (0, 0)
        if not 0 <= skipped <= removed or (not skipped and removed):
            raise ValueError('Invalid pretraining skip counts')
        return total_fields-skipped, None if total_positives is None else total_positives-removed

    device = torch.device(device)
    seed = y.SEED if seed is None else seed
    net = None
    done = positives = junk_fields = steps = 0
    for train, labels, junk in _chunks(fields, diameter_px):
        n = sum(map(len, labels.values()))
        usable, target = expected()
        if done + len(train) > usable or (target is not None and positives + n > target):
            raise ValueError('Pretraining input counts changed')
        # Allocate at least one pass over the picks and at least as many
        # updates as the interactive fit. The cosine decay spans the whole run.
        before, count, total = ((positives, n, target) if target is not None
                                else (done, len(train), usable))
        # A late skip shrinks the denominator. Account for steps already
        # taken so the last chunk still reaches the interactive fit budget.
        prior = steps if usable < total_fields else round(y.STEPS * before / total)
        share = round(y.STEPS * (before + count) / total) - prior
        updates = max(share, math.ceil(n / (y.BATCH - bool(junk))))
        for start in range(0, updates, STEPS_PER_SLOT):
            end = min(start + STEPS_PER_SLOT, updates)
            with gpu_scheduler.slot('production', trim=True, device=device):
                if start == 0:
                    y.check_grid([a.shape for a in train.values()],device,training=True)
                if net is None:
                    net = y._model(y.weight_path(), device, seed).train()
                    anchors, stride = y._anchors(device)
                    opt = torch.optim.AdamW(y._step_groups(net), weight_decay=.0005, fused=device.type=='cuda')
                    mixed = y.native_bf16(device)
                if start == 0:
                    crops = y._Crops(train, labels, device, seed + done, junk=junk)
                    selections = _selections(crops, updates)
                losses = []
                for i in range(start, end):
                    fraction = (before + count * i / updates) / total
                    factor = min(1., (steps + 1) / 8) * (.55 + .45 * math.cos(math.pi * fraction))
                    for group in opt.param_groups:
                        group['lr'] = group['peak'] * factor
                    tile, *targets = crops.draw(anchors, selections=selections[i])
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
                        raw = net(tile.contiguous(memory_format=torch.channels_last))
                    loss = y._loss(raw, anchors, stride, *targets)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                    opt.step()
                    losses.append(loss.detach())
                    steps += 1
                values = torch.stack(losses).cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite YOLO pretraining loss')
                if end == updates:
                    done += len(train)
                    positives += n
                    junk_fields += len(junk)
                    del crops, selections
            progress(done, positives, steps)
        del train, labels, junk
    usable, target = expected()
    if not done or done != usable or (target is not None and positives != target):
        raise ValueError('Pretraining input counts changed or there are no positive centres')
    net.zero_grad(set_to_none=True)
    info = dict(fields=done, positives=positives, steps=steps, junk_fields=junk_fields,
                loss=float(values[-1]), seed=seed)
    return net.eval().requires_grad_(False), info
