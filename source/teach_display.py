# SPDX-License-Identifier: AGPL-3.0-only
"""Floating point display pipeline. No display parameters enter a scoring engine."""
from collections import OrderedDict
from io import BytesIO
import math

import numpy as np
from PIL import Image
from scipy import fft


def default_filters(source):
    # The original is noisier; start around one fifth of a diameter.
    return dict(raw=max(3*source.pixel, min(35., round(.2*source.diameter*source.pixel, 2))),
                denoised=0.)


def lowpass(image, pixel, resolution):
    """Gaussian with half amplitude at 1/resolution. DCT imposes reflecting edges."""
    if resolution == 0:
        return image
    if not 2*pixel <= resolution <= max(200., 8*pixel):
        raise ValueError('Low-pass must be zero or between Nyquist and the slider limit')
    coeff = fft.dctn(image, type=2, norm='ortho')
    for axis,n in enumerate(image.shape):
        freq = np.arange(n, dtype=np.float64) / (2*n*pixel)
        transfer = np.exp2(-np.square(resolution*freq)).astype(np.float32)
        coeff *= transfer[:, None] if axis==0 else transfer
    return fft.idctn(coeff, type=2, norm='ortho', overwrite_x=True)


def standardize(a):
    # Use a bounded sample for robust statistics. Include the tails in the scale
    # when the MAD of featureless ice is tiny relative to the particle signal.
    stride = max(1, int(math.sqrt(a.size/160000)))
    values = a[::stride, ::stride].astype(np.float64)
    lo,mid,hi = np.percentile(values, [1,50,99])
    scale = max(1.4826*np.median(np.abs(values-mid)), (hi-lo)/8)
    if scale==0:
        scale = float(a.std(dtype=np.float64)) or 1.
    return np.float32((a - float(mid))/float(scale))


def render(z,contrast):
    # Soft roll-off in both tails. The default central slope is ~26 grey levels
    # per robust sigma, with headroom even for exceptionally dense contamination.
    tones = 127.5 + (124*2/np.pi)*np.arctan(z*(contrast/3))
    out = BytesIO()
    Image.fromarray(np.rint(tones).astype(np.uint8)).save(out,format='PNG',compress_level=1)
    return out.getvalue()


class Display:
    def __init__(self,source):
        self.source = source
        self.cache = OrderedDict()

    def png(self,field,kind,resolution=None,contrast=1.):
        if kind not in self.source.sources:
            raise ValueError('This image source is unavailable')
        if not .4 <= contrast <= 2.5:
            raise ValueError('Contrast must be between 0.4 and 2.5')
        if resolution is None:
            resolution = default_filters(self.source)[kind]
        key = field,kind,resolution
        if key not in self.cache:
            raw = self.source.plane(field,kind)
            self.cache[key] = standardize(lowpass(raw,self.source.pixel,resolution))
            while len(self.cache)>1 and (len(self.cache)>4 or
                                         sum(a.nbytes for a in self.cache.values())>64*1024**2):
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return render(self.cache[key],contrast)
