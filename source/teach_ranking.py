# SPDX-License-Identifier: AGPL-3.0-only
"""Rank single-particle proposals without changing detector scores or identities.

Each fit uses only labelled fields and (when available) features from an
independent pretraining partition. The same frozen YOLO weights must produce
the calibration, review and inference descriptors. Only the small fitted
statistics are needed alongside those weights for batch inference.
"""
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
import torch

import teach_discrimination as td
import teach_junk_score as junk
import teach_target_features as features

# Two spatial pools at each of YOLO11n's three feature scales.
_WIDTH = 2 * (64 + 128 + 256)
_MIN_POSITIVES = 8
_MAX_CALIBRATION = 4096
_MAX_JUNK = 3072
_MAX_REVIEW = 256
_MAX_REJECTS = 64


def _device(net):
    # Junk-only ranking also works without a feature extractor.
    first = next(net.parameters(), None) if net is not None else None
    return first.device if first is not None else torch.device('cpu')


def _indices(count, limit):
    # Deterministically spread the budget across the full annotation history,
    # retaining the most recent corrections. Never subsample inference picks.
    return np.linspace(0, count - 1, min(count, limit), dtype=int)


def _mask_points(mask, shape, protected, diameter, rng):
    if mask is None:
        return np.empty((0, 2))
    if not isinstance(mask, np.ndarray) or mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError('Expected a boolean junk mask on the working image grid.')
    # The registered CryoSPARC masks already contain eroded interiors.
    cells = np.flatnonzero(mask)
    ids = rng.choice(cells, min(len(cells), 1024), replace=False)
    xy = np.column_stack(np.unravel_index(ids, shape)[::-1]) + .5
    if len(protected):
        xy = xy[cKDTree(protected).query(xy)[0] > .60 * diameter]
    return xy[:24]


def _encode(net, image, xy, diameter):
    # Match the storage precision used in calibration. Smaller CPU batches
    # keep peak RAM bounded even with six rotated views per candidate.
    batch = 48 if _device(net).type == 'cuda' else 8
    views = features.encode(net, [image], [xy], diameter, batch=batch)[0]
    return views.mean(axis=1).astype(np.float16)


def _collect(net, sampler, images, marks, masks, *, encode, limit, reject_limit):
    """Sample marked fields only, returning positives, junk stats and rejections."""
    groups = defaultdict(list)
    positive, negative = [], []
    for mark in marks:
        key = mark['field']
        if mark['kind'] == 'positive':
            groups[key].append((mark['x'], mark['y']))
            positive.append(mark)
        elif mark['kind'] == 'negative':
            negative.append(mark)
        else:
            raise ValueError('Expected positive or negative particle labels.')

    # Group crops by field but keep label order for the training split.
    locations = defaultdict(list)
    accepted = _indices(len(positive), limit)
    n = len(accepted)
    rejects = _indices(len(negative), reject_limit)
    points = [positive[i] for i in accepted] + [negative[i] for i in rejects]
    for i, m in enumerate(points):
        locations[m['field']].append(i)

    embeddings = np.empty((n + len(rejects) if encode else 0, _WIDTH), np.float16)
    target = np.empty((n, junk._DIM), np.float32)
    interiors = []
    rng = np.random.default_rng(462)
    for key, indices in locations.items():
        image = images[key]
        xy = np.asarray([(points[i]['x'], points[i]['y']) for i in indices], dtype=float)
        ids = np.asarray(indices)
        centers = ids < n
        if encode:
            embeddings[ids] = _encode(net, image, xy, sampler.diameter)
        # Guard every known positive, including those outside the fit budget.
        mask = masks.get(key) if masks else None
        extra = _mask_points(mask, image.shape, groups[key], sampler.diameter, rng)
        stats = sampler.features(image, np.concatenate((xy[centers], extra)))
        k = int(centers.sum())
        target[ids[centers]] = stats[:k]
        if len(extra):
            interiors.append(stats[k:])
    other = np.concatenate(interiors) if interiors else np.empty((0, junk._DIM), np.float32)
    data = dict(positives=embeddings[:n], target_stats=target,
                junk_stats=other[_indices(len(other), _MAX_JUNK)])
    return data, embeddings[n:]


def make_calibration(net, images, marks, masks, diameter):
    """Build a bounded block for a frozen detector. Blocks concatenate by key."""
    sampler = junk._Sampler(diameter, _device(net))
    data, _ = _collect(net, sampler, images, marks, masks, encode=True,
                       limit=1024, reject_limit=0)
    return data


def _calibration(data):
    spec = {'positives': (_WIDTH, np.float16), 'target_stats': (junk._DIM, np.float32),
            'junk_stats': (junk._DIM, np.float32)}
    if data is None:
        return {k: np.empty((0, width), dtype) for k, (width, dtype) in spec.items()}
    if set(data) != set(spec):
        raise ValueError('Unexpected ranking calibration fields.')
    result = {}
    for k, (width, dtype) in spec.items():
        a = np.asarray(data[k])
        if a.ndim != 2 or a.shape[1] != width or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError('Invalid ranking calibration array.')
        result[k] = a[_indices(len(a), _MAX_JUNK if k == 'junk_stats' else _MAX_CALIBRATION)]
    if len(data['positives']) != len(data['target_stats']):
        raise ValueError('Expected one set of statistics per pretraining centre.')
    return result


def fit(net, images, marks, masks, diameter, *, calibration=None):
    """Add target prototypes with enough positives and contrast with explicit rejects."""
    prior = _calibration(calibration)
    n = len(prior['positives']) + sum(m['kind'] == 'positive' for m in marks)
    if not n:
        return None
    device = _device(net)
    sampler = junk._Sampler(diameter, device)
    # With a complete prototype bank the local descriptors are only needed
    # for a contrastive refit. Positive-only edits still update the junk fit.
    encode = n >= _MIN_POSITIVES and (len(prior['positives']) < _MIN_POSITIVES or
                                      any(m['kind'] == 'negative' for m in marks))
    local, rejects = _collect(net, sampler, images, marks, masks, encode=encode,
                              limit=_MAX_REVIEW, reject_limit=_MAX_REJECTS)
    target = np.concatenate([prior['target_stats'], local['target_stats']])
    interiors = np.concatenate([prior['junk_stats'], local['junk_stats']])
    stats = junk.JunkScore(sampler, *junk._fit(target, interiors))
    if n < _MIN_POSITIVES:
        return Ranker(net, stats)
    # A complete pretraining bank supplies an independent calibration split.
    # Manual positives additionally constrain the contrastive rejection margin.
    positives = prior['positives']
    if len(positives) < _MIN_POSITIVES:
        positives = np.concatenate([positives, local['positives']])
    bank = td.fit_prototypes(positives, device)
    head = td.fit_contrast(bank, positives, local['positives'], rejects)
    return Ranker(net, stats, bank, head)


class Ranker:
    def __init__(self, net, stats, bank=None, head=None):
        self.net = net
        self.stats = stats
        self.bank = bank
        self.head = head
        self.active = 'J' + ('P' if bank else '') + ('C' if head else '')

    @torch.inference_mode()
    def apply(self, image, picks):
        """Return copies in detector order. Eligibility stays with the caller."""
        if not picks:
            return []
        xy = np.asarray([(p['x'], p['y']) for p in picks], dtype=float)
        scores = np.asarray([p['score'] for p in picks], dtype=np.float32)
        j = self.stats.score(image, xy)
        p = np.ones(len(xy), np.float32)
        c = np.ones(len(xy), np.float32)
        if self.bank:
            for start in range(0, len(xy), 1000):
                block = slice(start, start + 1000)
                x = _encode(self.net, image, xy[block], self.stats.sampler.diameter)
                p[block] = td.typicality(x, self.bank).cpu().numpy()
                if self.head:
                    c[block] = td.discrimination(x, self.bank, self.head).cpu().numpy()
        combined = td.combine(scores, j, p, c)[-1]
        return [dict(pick, combined=float(value) if value < score else float(pick['score']))
                for pick, score, value in zip(picks, scores, combined, strict=True)]

    def state_dict(self):
        """Numeric parameters only, independent of calibration data and pixels."""
        out = {'junk_' + k: v for k, v in self.stats.state_dict().items()}
        for prefix, model in [('prototype_', self.bank), ('contrast_', self.head)]:
            if model:
                out.update({prefix + k: v.detach().cpu().numpy().copy() for k, v in model.items()})
        return out


def from_state(net, state, diameter):
    """Restore fitted parameters on the same grid, after validating detector identity externally."""
    dtype = np.dtype(np.float32)
    device = _device(net)
    junk_state = {k[5:]: np.asarray(v) for k, v in state.items() if k.startswith('junk_')}
    if any(a.dtype != np.float64 for a in junk_state.values()):
        raise ValueError('Invalid junk statistics type.')
    stats = junk.from_state(junk_state, device)
    if stats.sampler.diameter != diameter:
        raise ValueError('Ranking and detector particle diameters differ.')
    if len(junk_state) == len(state):
        return Ranker(net, stats)

    centers = np.asarray(state.get('prototype_centers'))
    if centers.ndim != 2 or not 1 <= len(centers) <= 32:
        raise ValueError('Expected one to 32 target prototypes.')
    shapes = {'prototype_mean': (_WIDTH,), 'prototype_spread': (_WIDTH,),
              'prototype_centers': (len(centers), _WIDTH), 'prototype_limits': (2,)}
    contrast = 'contrast_w' in state
    if contrast:
        shapes.update(contrast_w=(_WIDTH,), contrast_limits=(2,))
    if set(state) != {'junk_' + k for k in junk_state} | set(shapes):
        raise ValueError('Unexpected ranking parameters.')
    bank, head = {}, {}
    for key, shape in shapes.items():
        a = np.asarray(state[key])
        if a.dtype != dtype or a.shape != shape or not np.isfinite(a).all():
            raise ValueError('Invalid ranking array.')
        prefix, name = key.split('_', 1)
        if ((name == 'limits' and a[1] <= 0) or (name == 'spread' and np.any(a <= 0))):
            raise ValueError('Invalid ranking scale.')
        (bank if prefix == 'prototype' else head)[name] = torch.tensor(a, device=device)
    return Ranker(net, stats, bank, head or None)
