# SPDX-License-Identifier: AGPL-3.0-only
"""Optional CUDA training transforms. Return None to run the PyTorch reference.

The caller draws the same noise and descriptors for either implementation.
Keep the anchor geometry and discrete mask lookups in the reference path.
"""
import os
from threading import Lock
import warnings

import torch


_lock = Lock()
_kernels = None
_failed = set()
_status = dict(particle='unused', filament='unused')


def enabled():
    return os.environ.get('LIVE_PICKER_FUSED_CROPS') == '1'


def status():
    """Diagnostic for benchmarks, including cases where an opt-in fell back."""
    return _status.copy()


def _compile():
    # Import Triton only on the first opted-in CUDA crop. Its JIT resolves
    # these helper names in the kernel's module namespace at compilation.
    global tl, _pixel, _reflect, _sample
    import triton
    import triton.language as tl

    @triton.jit
    def _pixel(g, n):
        # grid_sample's align_corners=False mapping.
        return tl.fma(g + 1., n * 1., -1.) * .5

    @triton.jit
    def _reflect(p, n):
        # Reflect about the edges (-.5, n-.5), then clip to pixel centres.
        a = tl.abs(p + .5)
        turns = tl.floor(tl.div_rn(a, n * 1.))
        tail = a - turns * n
        pos = tl.where((turns.to(tl.int32) & 1) == 0, tail, n - tail)
        return tl.minimum(tl.maximum(pos - .5, 0.), n - 1.)

    @triton.jit
    def _sample(base, x, y, h, w, mask):
        left, top = tl.floor(x), tl.floor(y)
        ix, iy = left.to(tl.int32), top.to(tl.int32)
        row = iy * w + ix
        west, east = left + 1. - x, x - left
        north, south = top + 1. - y, y - top
        x0, x1 = (ix >= 0) & (ix < w), (ix >= -1) & (ix < w - 1)
        y0, y1 = (iy >= 0) & (iy < h), (iy >= -1) & (iy < h - 1)
        nw = tl.load(base + row, mask & x0 & y0, other=0.)
        ne = tl.load(base + row + 1, mask & x1 & y0, other=0.)
        sw = tl.load(base + row + w, mask & x0 & y1, other=0.)
        se = tl.load(base + row + w + 1, mask & x1 & y1, other=0.)
        value = nw * (north * west)
        value = tl.fma(ne, north * east, value)
        value = tl.fma(sw, south * west, value)
        return tl.fma(se, south * east, value)

    @triton.jit
    def particles(planes, fields, matrix, offset, zoom, center, rand, noise, out,
                  height, width, nf, table: tl.constexpr,
                  sf: tl.constexpr, so: tl.constexpr, sx: tl.constexpr,
                  batch: tl.constexpr, side: tl.constexpr, block: tl.constexpr):
        b = tl.program_id(1)
        p = tl.program_id(0) * block + tl.arange(0, block)
        area = side * side
        field = tl.load(fields + b * sf)
        ok = (p < area) & (field >= 0) & (field < nf)
        if table:
            row = planes + 3 * tl.minimum(tl.maximum(field, 0), nf - 1)
            base = tl.load(row).to(tl.pointer_type(tl.float32))
            h = tl.load(row + 1).to(tl.int32)
            w = tl.load(row + 2).to(tl.int32)
        else:
            h, w = height, width
            base = planes + field * 3 * h * w
        u = p % side + (.5 - side * .5) - tl.load(offset + b * so)
        v = p // side + (.5 - side * .5) - tl.load(offset + b * so + sx)
        m = matrix + 4 * b
        scale = tl.load(zoom + b)
        # Reproduce the row-vector inverse transform and normalization.
        x = tl.fma(v, tl.load(m + 2), u * tl.load(m))
        y = tl.fma(v, tl.load(m + 3), u * tl.load(m + 1))
        x = (x * scale + tl.load(center + 2 * b)) * tl.div_rn(2., w * 1.) - 1.
        y = (y * scale + tl.load(center + 2 * b + 1)) * tl.div_rn(2., h * 1.) - 1.
        x, y = _reflect(_pixel(x, w), w), _reflect(_pixel(y, h), h)
        gain = .8 + .4 * tl.load(rand + 5 * batch + b)
        bias = .44 + .12 * tl.load(rand + 6 * batch + b)
        jitter = .025 * tl.load(rand + 7 * batch + b)
        for c in tl.static_range(3):
            image = base + c * h * w
            val = _sample(image, x, y, h, w, ok)
            eps = tl.load(noise + (b * 3 + c) * area + p, p < area, other=0.)
            val = (val - .5) * gain + bias + eps * jitter
            tl.store(out + (b * area + p) * 3 + c,
                     tl.minimum(1., tl.maximum(0., val)), p < area)

    @triton.jit
    def filaments(planes, grid, angle, flip, contrast, sigma, noise, out, h, w,
                  batch: tl.constexpr, area: tl.constexpr, block: tl.constexpr):
        b = tl.program_id(1)
        p = tl.program_id(0) * block + tl.arange(0, block)
        ok = p < area
        i = b * area + p
        x = _pixel(tl.load(grid + i * 2, ok, other=0.), w)
        y = _pixel(tl.load(grid + i * 2 + 1, ok, other=0.), h)
        # The same zero-padded interpolation operates on the image, target,
        # weight, two mass-weighted axial components and orientation mass.
        stride = batch * area
        im = _sample(planes, x, y, h, w, ok)
        eps = tl.load(noise + i, ok, other=0.)
        tl.store(out + i, im * tl.load(contrast + b) + eps * tl.load(sigma + b), ok)
        for j in tl.static_range(3):
            channel = 1 + j + (j // 2) * 2
            value = _sample(planes + channel * h * w, x, y, h, w, ok)
            tl.store(out + channel * stride + i, value, ok)
        c = _sample(planes + 3 * h * w, x, y, h, w, ok)
        s = _sample(planes + 4 * h * w, x, y, h, w, ok)
        a = 2. * tl.load(angle + b)
        u, v = tl.cos(a), tl.sin(a)
        tl.store(out + 3 * stride + i, c * u + s * v, ok)
        tl.store(out + 4 * stride + i, (s * u - c * v) * tl.load(flip + b), ok)

    return dict(particle=particles, filament=filaments)


def _launch(name, device, grid, *args):
    global _kernels
    key = name, device
    if key in _failed:
        return False
    try:
        with torch.cuda.device(device):
            if _kernels is None:
                with _lock:
                    if _kernels is None:
                        _kernels = _compile()
            # Explicit FMA only where the corresponding CUDA implementation
            # combines products. Preserve separate eager pointwise operations.
            _kernels[name][grid](*args, enable_fp_fusion=False)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        # Missing compiler or unsupported architecture. Leave random number
        # generation outside this function so the fallback uses the same draw.
        _failed.add(key)
        _status[name] = type(exc).__name__
        warnings.warn(f'Fused {name} crops unavailable ({type(exc).__name__}). Using PyTorch.',
                      RuntimeWarning, stacklevel=2)
        return False
    _status[name] = 'triton'
    return True


def _dense(device, *values):
    return all(t.device == device and t.dtype == torch.float32
               and t.is_contiguous() and not t.requires_grad for t in values)


class _Planes:
    """Private, per-fit references keep all absolute device addresses live."""
    def __init__(self, images):
        self.planes = tuple(images)
        self.table = torch.tensor([(x.data_ptr(), *x.shape[-2:]) for x in images],
                                  dtype=torch.int64, device=images[0].device)


def prepare(images):
    """Index an existing list without restacking or duplicating full images."""
    if (enabled() and not torch.is_tensor(images) and len(images) > 1 and images[0].is_cuda
            and _dense(images[0].device, *images)
            and all(t.ndim == 4 and t.shape[:2] == (1,3)
                    and 0 < t.numel() < 2**31 for t in images)):
        return _Planes(images)
    return images


def particle(images, fields, matrix, offset, zoom, center, rand, noise):
    """Directly gather rotated tiles from the source planes, writing channels-last."""
    if not enabled() or not noise.is_cuda:
        return None
    d = noise.device
    table = isinstance(images, _Planes)
    if table:
        planes = images.table
        if planes.device != d:
            return None
        h, w, nf = 0, 0, len(images.planes)
    else:
        if not torch.is_tensor(images):
            if len(images) != 1:
                return None
            images = images[0]
        if (images.ndim != 4 or images.shape[1] != 3 or not _dense(d, images)
                or not 0 < images.numel() < 2**31):
            return None
        planes = images
        nf, _, h, w = images.shape
    b, c, s, t = noise.shape
    if (c != 3 or s != t
            or fields.shape != (b,) or fields.dtype != torch.long or fields.device != d
            or not _dense(d, matrix, zoom, center, rand, noise)
            or matrix.shape != (b,2,2) or rand.shape != (8,b)
            or center.shape != (b,2) or zoom.shape != (b,)
            or offset.shape != (b,1,2) or offset.dtype != torch.float32
            or offset.device != d or offset.requires_grad):
        return None
    block = 256
    out = torch.empty_like(noise, memory_format=torch.channels_last)
    if _launch('particle', d, ((s*s+block-1)//block,b),
               planes, fields, matrix, offset, zoom, center, rand, noise, out,
               h, w, nf, table, fields.stride(0), offset.stride(0),
               offset.stride(2), b, s, block):
        return out


def filament(data, grid, angle, flip, contrast, sigma, noise):
    """Jointly sample all six filament planes, rotate the axes and jitter the image."""
    if not enabled() or not noise.is_cuda:
        return None
    b, h, w = noise.shape
    d = noise.device
    if (data.ndim != 4 or data.shape[:2] != (1,6) or grid.shape != (b,h,w,2)
            or not _dense(d, data, grid, angle, flip, contrast, sigma, noise)
            or any(t.shape != (b,1,1) for t in (angle,flip,contrast,sigma))):
        return None
    block = 128
    out = noise.new_empty((6,b,h,w))
    if _launch('filament', d, ((h*w+block-1)//block,b),
               data, grid, angle, flip, contrast, sigma, noise, out,
               *data.shape[-2:], b, h*w, block):
        im, positive, weight, c, s, mass = out.unbind()
        return im[:,None], positive, weight, c, s, mass
