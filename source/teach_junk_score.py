# SPDX-License-Identifier: AGPL-3.0-only
"""Training-calibrated soft junk penalties for single-particle YOLO proposals.

Use the same registered, intensity-scaled micrographs as the detector, before
local normalisation. Coordinates are in pixels from the image corner. Only
fit_junk needs training labels. The scorer cannot read masks or references.
"""
import numpy as np
import torch

_VERSION = 1
_DIM = 7
_BATCH = 256
_FLOOR = .05


def _points(xy):
    a = np.asarray(xy, dtype=np.float32)
    if a.shape == (0,):
        return np.empty((0, 2), np.float32)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
        raise ValueError('Expected finite (x, y) centres')
    return np.ascontiguousarray(a)


class _Sampler:
    """Work scales with candidate count. Cap sampling at 48 points per diameter."""
    def __init__(self, diameter, device):
        if not np.isfinite(diameter) or diameter <= 0:
            raise ValueError('Expected a positive particle diameter in pixels')
        self.diameter = float(diameter)
        self.device = torch.device(device)
        spacing = max(1., diameter / 48.)
        half = int(np.ceil(.8*diameter/spacing))
        v, u = np.mgrid[-half:half+1, -half:half+1]
        radius = np.hypot(u, v) * spacing / diameter
        offsets = []
        for pick in (radius < .45, (radius >= .45) & (radius < .8)):
            # Tiny diameters can have no usable ring. Reuse the centre.
            a = np.column_stack([u[pick], v[pick]]) * spacing
            offsets.append(a if len(a) else np.zeros((1, 2)))
        self.core = len(offsets[0])
        self.offsets = torch.as_tensor(np.vstack(offsets), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def features(self, image, xy):
        xy = _points(xy)
        if not len(xy):
            return np.empty((0, _DIM), np.float32)
        a = np.asarray(image)
        if a.ndim != 2 or a.dtype.kind not in 'iuf' or min(a.shape) < 1:
            raise ValueError('Expected a real micrograph')
        h, w = a.shape
        if np.any(xy < 0) or np.any(xy >= [w, h]):
            raise ValueError('Expected centres inside the micrograph')
        plane = torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=self.device)
        features = []
        for coords in torch.as_tensor(xy, device=self.device).split(_BATCH):
            x, y = torch.floor(coords[:, None] + self.offsets).long().unbind(-1)
            valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
            samples = plane[y.clamp(0, h-1), x.clamp(0, w-1)]
            # Avoid mistaking artificial padding at the image edge for a sharp feature.
            samples = samples - samples[:, self.core//2:self.core//2+1]
            core, ring = samples[:, :self.core], samples[:, self.core:]
            keep, surround = valid[:, :self.core], valid[:, self.core:]

            def moments(z, mask):
                n = mask.sum(1).clamp_min(1)
                mu = (z*mask).sum(1)/n
                centered = (z-mu[:, None])*mask
                sd = (centered.square().sum(1)/n).sqrt()
                mad = centered.abs().sum(1)/n
                return mu, sd, mad

            mu, sd, mad = moments(core, keep)
            outer, noise, outer_mad = moments(ring, surround)
            # Ring may be entirely outside very small images.
            enough = surround.any(1)
            outer = torch.where(enough, outer, mu)
            noise = torch.where(enough, noise, sd)
            outer_mad = torch.where(enough, outer_mad, mad)
            scale = (sd + noise).clamp_min(1.e-7)
            row = torch.stack((sd, noise, sd/scale, (mu-outer)/scale,
                               (mu-outer).abs()/scale, mad/sd.clamp_min(1.e-7),
                               outer_mad/noise.clamp_min(1.e-7)), 1)
            features.append(row)
        result = torch.cat(features).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError('Invalid sampled intensities')
        return result


def _logits(features, center, scale, coef):
    x = np.clip((features-center)/scale, -5., 5.)
    return x@coef[1:] + coef[0]


def _fit(pos, neg):
    """Class-balanced ridge logistic fit in seven dimensions, independent of YOLO."""
    z = np.concatenate((pos, neg)).astype(np.float64)
    center, scale = z.mean(0), z.std(0).clip(1.e-6)
    coef = np.zeros(_DIM+1)
    if len(neg):
        x = np.column_stack((np.ones(len(z)), np.clip((z-center)/scale, -5., 5.)))
        label = np.arange(len(z)) >= len(pos)
        weight = np.where(label, .5/len(neg), .5/len(pos))
        ridge = np.diag([1.e-6]+[.05]*_DIM)
        for _ in range(12):
            p = 1./(1.+np.exp(-np.clip(x@coef, -40., 40.)))
            g = x.T@(weight*(p-label))+ridge@coef
            h = (x.T*(weight*p*(1.-p)))@x+ridge
            step = np.linalg.solve(h, g)
            coef -= step
            if np.max(np.abs(step)) < 1.e-8:
                break

    # Preserve the positive range, with extra guard for very few labels.
    sd = z[:len(pos), 0]
    median = np.median(sd)
    spread = 1.4826*np.median(np.abs(sd-median))
    onset = max(np.quantile(sd, .99), median+3.5*spread, median*1.25, 1.e-6)
    width = max(.25*median, spread, 1.e-6)
    scores = _logits(z, center, scale, coef)
    risk = max(np.quantile(scores[:len(pos)], .99), 1.4)
    # With no demonstrated class separation, retain just the contrast test.
    enable = float(len(neg) >= 5 and len(pos) >= 5 and
                   np.mean(scores[len(pos):] > risk) > .02)
    return center, scale, coef, np.array([onset, width, risk, enable])


class JunkScore:
    def __init__(self, sampler, center, scale, coef, limits):
        self.sampler = sampler
        self.center, self.scale, self.coef, self.limits = center, scale, coef, limits

    def score(self, image, xy):
        """Return confidence multipliers in proposal order, never a replacement class score."""
        f = self.sampler.features(image, xy)
        onset, width, risk, enable = self.limits
        contrast = (f[:, 0]-onset)/width
        model = (_logits(f, self.center, self.scale, self.coef)-risk)/1.5
        # Saturating smoothstep with a completely neutral interior. A classifier
        # alert without extreme core contrast has a gentler maximum penalty.
        def ramp(t):
            t = np.clip(t, 0., 1.)
            return t*t*(3.-2.*t)
        reduction = np.maximum((1.-_FLOOR)*ramp(contrast), .8*enable*ramp(model))
        return (1.-reduction).astype(np.float32)

    def state_dict(self):
        """Small numeric arrays suitable for np.savez without pickled objects."""
        return dict(header=np.array([_VERSION, self.sampler.diameter]), center=self.center.copy(),
                    scale=self.scale.copy(), coef=self.coef.copy(), limits=self.limits.copy())


def from_state(state, device):
    spec = dict(header=2, center=_DIM, scale=_DIM, coef=_DIM+1, limits=4)
    if set(state) != set(spec):
        raise ValueError('Unexpected junk scorer fields')
    arrays = {}
    for key, size in spec.items():
        a = np.array(state[key], dtype=np.float64, copy=True)
        if a.shape != (size,) or not np.isfinite(a).all():
            raise ValueError('Invalid junk scorer weights')
        arrays[key] = a
    version, diameter = arrays.pop('header')
    onset, width, _, enable = arrays['limits']
    if (version != _VERSION or np.any(arrays['scale'] <= 0) or
            onset <= 0 or width <= 0 or enable not in (0., 1.)):
        raise ValueError('Unsupported junk scorer settings')
    return JunkScore(_Sampler(diameter, device), **arrays)


def fit_junk(images, positives, negatives, diameter, device):
    """Fit on accepted centres and protected junk interiors of training images only.

    All three mappings use micrograph IDs as keys. Supply the diameter in pixels.
    An empty negative mapping gives a positive-only contrast envelope.
    """
    sampler = _Sampler(diameter, device)
    pos, neg = [], []
    for uid in dict.fromkeys((*positives, *negatives)):
        p, n = _points(positives.get(uid, [])), _points(negatives.get(uid, []))
        if len(p)+len(n):
            f = sampler.features(images[uid], np.concatenate((p, n)))
            pos.append(f[:len(p)])
            neg.append(f[len(p):])
    if not any(map(len, pos)):
        raise ValueError('Need positive particle centres to calibrate junk scores')
    return JunkScore(sampler, *_fit(np.concatenate(pos), np.concatenate(neg)))
