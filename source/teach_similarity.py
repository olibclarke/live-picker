# SPDX-License-Identifier: AGPL-3.0-only
"""Single-example Particle Curator rotational CC for the Teach gallery.

Use registered original or denoised pixels. The search source is independent
of the model input, display source, contrast and filtering. Each
TeachingSession owns a separate, bounded in-memory cache.
"""
from collections import OrderedDict
import math
from threading import Lock

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter


_SIDE = 96                           # 1.5 diameters at 64 pixels per diameter
_ANGLES, _RADII, _MODES = 64, 16, 16
_BATCH = 64
_CACHE_ROWS = 8192                   # 1 KiB of coefficients per centre
_CENTER = (_SIDE - 1) / 2
_DIAMETER = _SIDE / 1.5


def _polar_grid():
    """Particle Curator's bilinear polar lookup and radial area taper."""
    theta = np.arange(_ANGLES)[:, None] * (2 * np.pi / _ANGLES)
    radius = (np.arange(_RADII) + .5) * (.70 / _RADII)
    y = _CENTER + np.sin(theta) * radius * _DIAMETER
    x = _CENTER + np.cos(theta) * radius * _DIAMETER
    j, i = y.astype(np.intp), x.astype(np.intp)
    v, u = y - j, x - i
    base = j * _SIDE + i
    terms = ((base, (1 - v) * (1 - u)), (base + 1, (1 - v) * u),
             (base + _SIDE, v * (1 - u)), (base + _SIDE + 1, v * u))
    taper = .5 + .5 * np.cos(np.pi * np.clip((radius - .49) / .21, 0, 1))
    return tuple((i, w.astype(np.float32)) for i, w in terms), radius * taper**2


_TERMS, _WEIGHTS = _polar_grid()


def _crop(plane, xy, offsets, sigma):
    """Bilinear square crop, with the visible mean outside the field."""
    h, w = plane.shape
    # Teach measures from the corner, Curator from the first pixel centre.
    x, y = xy[0] - .5 + offsets, xy[1] - .5 + offsets
    outside = ((x < -.5) | (x >= w - .5))[None, :] | ((y < -.5) | (y >= h - .5))[:, None]
    if sigma:
        # Sparse queries only need this patch and the Gaussian support.
        pad = math.ceil(4 * sigma) + 2
        left, top = max(0, math.floor(x[0]) - pad), max(0, math.floor(y[0]) - pad)
        right, bottom = math.ceil(x[-1]) + pad, math.ceil(y[-1]) + pad
        plane = gaussian_filter(plane[top:bottom, left:right], sigma)
        x, y = x - left, y - top
        h, w = plane.shape
    # Interpolate along the two axes separately to reuse the horizontal
    # samples, especially when enlarging small particles.
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    i, j = x.astype(np.intp), y.astype(np.intp)
    u, v = x - i, (y - j)[:, None]
    rows = plane[j[0]:j[-1] + 2]
    j -= j[0]
    z = (1 - u) * rows[:, i] + u * rows[:, np.minimum(i + 1, w - 1)]
    tile = ((1 - v) * z[j] + v * z[np.minimum(j + 1, len(rows) - 1)]).astype(np.float32)
    if outside.any():
        visible = tile[~outside]
        # Avoid manufacturing an edge on flat input via float32 summation.
        if visible.size and np.all(visible == visible[0]):
            return np.full_like(tile, visible[0])
        with np.errstate(over="ignore", invalid="ignore"):
            mean = visible.mean() if visible.size else 0.
        tile[outside] = mean if np.isfinite(mean) else visible.mean(dtype=np.float64)
    return tile


def _describe(crops):
    """Keep Curator's first 16 angular modes and float16 cache precision."""
    x = crops - crops.mean(axis=(1, 2), keepdims=True, dtype=np.float64)
    peak = np.max(np.abs(x), axis=(1, 2), keepdims=True)
    x /= np.where(peak > 0, peak, 1)
    smooth = gaussian_filter(x.astype(np.float32), (0, 1.5, 1.5))
    flat = smooth.reshape(len(crops), -1)
    polar = np.zeros((len(crops), _ANGLES, _RADII), dtype=np.float32)
    for index, coeff in _TERMS:
        polar += flat[:, index] * coeff
    mean = (polar * _WEIGHTS).sum(axis=(1, 2)) / (_ANGLES * _WEIGHTS.sum())
    polar -= mean[:, None, None]
    polar *= np.sqrt(_WEIGHTS)
    z = fft.rfft(polar, axis=1, norm="ortho")[:, :_MODES].copy()
    z[:, 1:] *= np.sqrt(2.)
    out = z.view(np.float32)
    norm = np.linalg.norm(out.reshape(len(out), -1), axis=1)
    out[norm < 1e-6] = 0
    out /= np.maximum(norm, 1e-6)[:, None, None]
    return out.astype(np.float16)


def _decode(rows):
    z = np.asarray(rows, dtype=np.float32)
    norm = np.linalg.norm(z.reshape(len(z), -1), axis=1)
    z /= np.where(norm > 0, norm, 1)[:, None, None]
    return z.view(np.complex64)


def _position(p, shape):
    if not isinstance(p, dict) or any(
        isinstance(p.get(k), bool) or not isinstance(p.get(k), (int, float, np.integer, np.floating))
        or not 0 <= p[k] < n for k, n in zip(("x", "y"), shape[::-1])
    ):
        raise ValueError("Expected a particle centre inside the micrograph.")
    return float(p["x"]), float(p["y"])


def _plane(image, diameter):
    if (not isinstance(image, np.ndarray) or image.ndim != 2 or not image.size
            or image.dtype.kind not in "fiu" or diameter > max(image.shape)):
        raise ValueError("Check the micrograph geometry and particle diameter.")
    a = np.asarray(image, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError("The micrograph contains non-finite pixels.")
    return a


class GallerySimilarity:
    """Query immutable, session-local planes, reusing crops across reorders."""

    def __init__(self):
        self._cache = OrderedDict()
        self._lock = Lock()

    def _blocks(self, field, plane, points, diameter, source):
        key = source, field, plane.shape, diameter
        step = diameter / _DIAMETER
        offsets = (np.arange(_SIDE) - _CENTER) * step
        sigma = .5 * math.sqrt(step * step - 1) if step > 1.05 else 0.
        for start in range(0, len(points), _BATCH):
            coords = [_position(p, plane.shape) for p in points[start:start + _BATCH]]
            new = {}
            for xy in coords:
                if (key, xy) in self._cache:
                    self._cache.move_to_end((key, xy))
                else:
                    new[xy] = None
            if new:
                if sigma and (len(new) / len(coords) * (len(points) - start)
                              * (1.5 * diameter)**2 >= plane.size):
                    # Many overlapping windows share one antialias pass.
                    plane = gaussian_filter(plane, sigma)
                    sigma = 0.
                crops = np.stack([_crop(plane, xy, offsets, sigma) for xy in new])
                for xy, row in zip(new, _describe(crops)):
                    # A row view would retain the whole batch upon eviction.
                    self._cache[key, xy] = row.copy()
                    if len(self._cache) > _CACHE_ROWS:
                        self._cache.popitem(last=False)
            yield _decode([self._cache[key, xy] for xy in coords])

    def score(self, field, plane, candidates, example_field, example_plane, example, diameter, source):
        """Return maximum normalized CC over 64 rotations in candidate order."""
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0
               for i in (field, example_field)):
            raise ValueError("Unknown micrograph.")
        if (not isinstance(candidates, (list, tuple)) or not isinstance(source, str)
                or source not in ("raw", "denoised")
                or isinstance(diameter, bool) or not isinstance(diameter, (int, float, np.floating, np.integer))
                or not 0 < diameter < math.inf):
            raise ValueError("Check the suggestions, search source and particle diameter.")
        diameter = float(diameter)
        a = _plane(plane, diameter)
        b = a if example_plane is plane else _plane(example_plane, diameter)
        scores = []
        with self._lock:
            ref = next(self._blocks(example_field, b, [example], diameter, source))[0].conj()
            # The real inverse FFT already reconstructs both frequency signs.
            ref[1:] *= .5
            for z in self._blocks(field, a, candidates, diameter, source):
                cross = (z * ref).sum(axis=2)
                corr = fft.irfft(cross, n=_ANGLES, axis=1, norm="forward")
                scores.extend(np.clip(corr.max(axis=1), -1, 1).tolist())
        return scores
