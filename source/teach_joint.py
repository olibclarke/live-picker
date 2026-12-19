# SPDX-License-Identifier: AGPL-3.0-only
"""Live multiclass YOLO for one immutable sample, input and species schema."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from threading import RLock
from time import perf_counter

import numpy as np
import torch

import species_joint as joint
from teach_unet import painted_pixels
import teach_yolo as y


@dataclass(frozen=True)
class _Revision:
    marks: tuple
    strokes: tuple
    fields: frozenset
    represented: frozenset

    def extends(self, old):
        # Never carry deleted, repositioned or relabelled examples into the
        # next fit. Introducing a new species needs a full fit of its head.
        return (self.represented == old.represented and self.fields >= old.fields
                and self.marks[:len(old.marks)] == old.marks
                and self.strokes[:len(old.strokes)] == old.strokes)


def _revision(images, marks, strokes, masks, nc):
    def species(item):
        k = item.get('species', 0)
        if type(k) is not int or not 0 <= k < nc:
            raise ValueError('Choose a species from this sample.')
        return k

    points = tuple((m['field'], m['x'], m['y'], species(m), m['kind']) for m in marks)
    if any(p[-1] not in ('positive', 'negative') for p in points):
        raise ValueError('Expected a positive centre or a rejection.')
    represented = frozenset(p[3] for p in points if p[4] == 'positive')
    if not represented:
        raise ValueError('Mark a particle centre first.')
    paths = tuple((s['field'], species(s), sha256(json.dumps(
        [s['points'], s['radius']], allow_nan=False).encode()).digest()) for s in strokes)
    fields = set()
    for i in {p[0] for p in points} | {s[0] for s in paths}:
        mask = masks.get(i) if masks else None
        if mask is not None and (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
                                 or mask.shape != images[i].shape):
            raise ValueError('Expected a boolean junk mask on the input image grid.')
        digest = sha256(np.ascontiguousarray(mask)).digest() if mask is not None else None
        fields.add((i, digest))
    return _Revision(points, paths, frozenset(fields), represented)


def _examples(revision, images, masks, strokes, diameters, previous=None):
    """Only marked training fields enter the fit. Keep the original image grid."""
    fields = sorted(i for i, _ in revision.fields)
    indices = {i: n for n, i in enumerate(fields)}
    train = [images[i] for i in fields]
    junk = [masks.get(i) for i in fields] if masks else None
    positive, negative = ([[] for _ in fields] for _ in range(2))
    recent = set()
    recent_neg = []
    for j, (i, x, v, k, kind) in enumerate(revision.marks):
        n = indices[i]
        target = positive if kind == 'positive' else negative
        if previous and j >= len(previous.marks):
            if kind == 'positive':
                recent.add((n, len(target[n])))
            else:
                recent_neg.append((n, len(target[n])))
        target[n].append((x, v, k))
    # The training tiles store each field's positives followed by its negatives.
    recent.update((n, len(positive[n]) + j) for n, j in recent_neg)
    groups = {}
    for (i, k, _), stroke in zip(revision.strokes, strokes):
        groups.setdefault((indices[i], k), []).append(stroke)
    brushes = {}
    for (n, k), paths in groups.items():
        marks = [dict(kind='positive', x=x, y=v) for x, v, c in positive[n] if c == k]
        mask = painted_pixels(train[n].shape, paths, marks, diameters[k])
        if n not in brushes:
            brushes[n] = np.zeros(mask.shape, dtype=np.uint8)
        brushes[n][mask] |= 1 << k
    return train, positive, negative, junk, brushes, recent


class JointEngine:
    """Cache exact fits for undo and fine-tune compatible additions in place of a full fit."""
    @property
    def live_previews(self):
        return os.environ.get('LIVE_PICKER_TWO_STAGE','1')!='0'

    def __init__(self, device, species, pixel):
        self.device = torch.device(device)
        self.names = tuple(s['name'] for s in species)
        if (not 2 <= len(self.names) <= 8 or len(set(self.names)) != len(self.names)
                or not all(isinstance(n, str) and n.strip() for n in self.names)):
            raise ValueError('Expected two to eight distinct species names.')
        if not math.isfinite(pixel) or pixel <= 0:
            raise ValueError('Expected a positive pixel size.')
        self.diameters = tuple(s['diameter_A'] / pixel for s in species)
        joint._geometry(self.diameters)
        self._models = OrderedDict()
        self._lock = RLock()

    def get_model(self, model_id):
        with self._lock:
            return next((net for net, info in self._models.values()
                         if info['model_id'] == model_id), None)

    def _fit(self, revision, images, masks, strokes, previous, initial, field, progress):
        train, positive, negative, junk, brushes, recent = _examples(
            revision, images, masks, strokes, self.diameters, previous)
        # Keep the two-species GPU benchmark budget for a full fit. Sparse
        # additions use the same short correction pass as the benchmark.
        steps = y.STEPS
        if self.device.type == 'cuda' and len(revision.represented) > 1:
            steps *= 2
        if previous is not None:
            added = len(recent) + len(strokes) - len(previous.strokes)
            steps = min(steps, max(8, math.ceil(added / 4)))
        stats = [dict(positives=0, negatives=0, strokes=0) for _ in self.names]
        for _, _, _, k, kind in revision.marks:
            stats[k][kind + 's'] += 1
        for _, k, _ in revision.strokes:
            stats[k]['strokes'] += 1
        info = dict(positives=sum(map(len, positive)), negatives=sum(map(len, negative)),
                    fields=len(train), strokes=len(strokes), species_stats=stats,
                    steps=steps, warm_start=initial is not None, device=str(self.device),
                    recipe=joint.RECIPE, seed=y.SEED, ranking_available=False, trained=True)
        preview = None
        if progress is not None and self.live_previews and previous is None:
            _, scale = joint._geometry(self.diameters)
            shape = joint.grid_shape(images[field].shape, scale)
            preview = y._live_preview(progress, steps, shape, self.device,
                                      lambda net: self._picks(net, images[field], revision))
        net = joint.fit(train, positive, junk, diameters=self.diameters, names=self.names,
                        negatives=negative, initial=initial, brushes=brushes, stats=info, recent=recent,
                        steps=steps, device=self.device, seed=y.SEED, preview=preview)
        info['model_id'] = y.state_id(net)
        return net, info

    def score(self, images, marks, field, diameter, *, strokes=(), masks=None, progress=None):
        # The session creates a new worker when the schema or input changes.
        # Its single-class diameter is intentionally unused by the joint fit.
        start = perf_counter()
        revision = _revision(images, marks, strokes, masks, len(self.names))
        with self._lock:
            cached = self._models.get(revision)
            if cached is not None:
                self._models.move_to_end(revision)
                net, info = cached
            else:
                previous, initial = next(((old, net) for old, (net, _) in reversed(self._models.items())
                                          if revision.extends(old)), (None, None))
        if cached is None:
            net, info = self._fit(revision, images, masks, strokes, previous, initial, field, progress)
            with self._lock:
                self._models[revision] = net, info
                while len(self._models) > 4:
                    self._models.popitem(last=False)
        ready = perf_counter()
        _,scale = joint._geometry(self.diameters)
        y.check_grid([joint.grid_shape(images[field].shape,scale)],self.device,training=False)
        picks = self._picks(net, images[field], revision)
        return picks, dict(info, new_steps=0 if cached else info['steps'], cache_hit=bool(cached),
                           fit_seconds=ready-start, score_seconds=perf_counter()-ready)

    def _picks(self, net, image, revision):
        all_rows = joint.predict(net, image, self.diameters, gap_species=revision.represented)
        picks = [dict(x=float(x), y=float(v), score=float(score), species=k, score_gap=float(gap))
                 for k, rows in enumerate(all_rows) if k in revision.represented
                 for x, v, score, gap in rows]
        picks.sort(key=lambda p: -p['score'])
        return picks
