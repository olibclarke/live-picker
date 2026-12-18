# SPDX-License-Identifier: AGPL-3.0-only
"""Dense rotation search for the click-only picker. No proposal or model inputs.

The FFT evaluates real-space weighted sliding dot products. The circular
aperture has a flat core out to 0.45 diameter, then tapers to zero by 0.65.
A fixed aperture permits sharing the weighted image mean and variance over
all angles and clicks. Coordinates are pixels from the upper left corner.
"""
from collections import OrderedDict
import math
import os
from threading import RLock
import weakref

import numpy as np
from PIL import Image
from scipy import fft, ndimage


def _resize(a, shape):
    if a.shape == shape:
        return a
    # Float bilinear enlargement shares the same pixel-centre convention.
    # This hot path also runs on fully cached undo and redo requests.
    if all(hi>=lo for hi,lo in zip(shape,a.shape)):
        return np.array(Image.fromarray(a).resize(shape[::-1],Image.Resampling.BILINEAR))
    # grid_mode=True maps the complete detector extent, including half-pixels.
    return ndimage.zoom(a, (shape[0]/a.shape[0], shape[1]/a.shape[1]),
                        order=1, mode="reflect", grid_mode=True, prefilter=False)


def _geometry(shape, diameter, resolution):
    step = max(1.,diameter/resolution)
    hw = tuple(max(1,round(n/step)) for n in shape)
    sy,sx = (n/m for n,m in zip(shape,hw))
    r = math.ceil(.65*diameter/min(sx,sy))
    v = np.arange(-r,r+1,dtype=np.float64)
    dx,dy = np.meshgrid(v*sx,v*sy)
    taper = np.clip((np.hypot(dx,dy)/diameter-.45)/.20,0.,1.)
    w = .5+.5*np.cos(np.pi*taper)
    return hw,dx,dy,w/w.sum()


def _prepared(a, diameter, resolution, highpass=False):
    if a.ndim != 2 or not a.size or a.dtype.kind!="f" or not np.isfinite(a).all():
        raise ValueError("Expected a finite 2D floating-point micrograph")
    # Center the full field before computing local second moments to avoid
    # catastrophic cancellation on data with a large arbitrary DC component.
    x = a.astype(np.float64)
    x -= x.mean()
    sd = x.std()
    if sd:
        x /= sd
    x = x.astype(np.float32)
    step = diameter/resolution
    if step>1.:
        x = ndimage.gaussian_filter(x,.46*math.sqrt(step*step-1.),mode="reflect")
    if highpass:
        # Remove broad ice and contrast gradients before rotating or rescaling.
        # The same physical filter is applied on both sides of the correlation.
        x -= ndimage.gaussian_filter(x,.10*diameter,mode="reflect")
    return x


def _templates(a, x, y, dx, dy, w, angles, *, origin=None):
    theta = np.arange(angles,dtype=np.float64)[:,None,None]*(2*math.pi/angles)
    c,s = np.cos(theta),np.sin(theta)
    # Sample the original plane at each rotated offset, including reflected
    # edge context. Avoid rotating an already interpolated or cropped patch.
    u,v = x-.5+c*dx-s*dy, y-.5+s*dx+c*dy
    if origin is not None:
        # Frozen templates are cropped after preparing the original field.
        # Rotate in its coordinate system before translating into the crop.
        u -= origin[0]
        v -= origin[1]
    views = ndimage.map_coordinates(a,[v,u],order=1,mode="reflect",
                                    output=np.float64,prefilter=False)
    views -= (views*w).sum((1,2),keepdims=True)
    scale = np.sqrt((views**2*w).sum((1,2),keepdims=True))
    kernels = np.divide(views*w,scale,out=np.zeros_like(views),where=scale>1.e-6)
    return kernels.astype(np.float32)


def _combine(responses, shape, full_shape):
    """Apply the same signed rejection rule to live and frozen responses."""
    positive = np.full(shape,-1.,np.float32)
    negative = np.full(shape,-1.,np.float32)
    has_negative = False
    for kind,response in responses:
        has_negative |= kind=="negative"
        out = positive if kind=="positive" else negative
        np.maximum(out,response,out=out)
    # A negative matching as well as the best positive caps its score
    # at 0.18. Fade the penalty to zero once the positive leads by 0.18.
    if has_negative:
        penalty = np.clip((negative-positive+.18)/.18,0.,1.)
        positive -= penalty*np.maximum(negative-.18,0.)
        np.maximum(positive,-1.,out=positive)
    return _resize(positive,full_shape)


class TemplateEngine:
    """Maximum signed NCC over rotated positive templates, with negative feedback.

    Image arrays must be immutable during a sample. Cache entries also check
    object identity via weak references, so an image can be replaced at any
    field ID and samples are never pinned by the cache. Returned maps belong
    to the caller. Optional CUDA uses the same apertures and sampling grid.
    """
    def __init__(self,device="cpu",*,angles=24,resolution=30,cache_mb=192,workers=None,highpass=False):
        self.device = str(device)
        if self.device!="cpu" and self.device.split(":")[0]!="cuda":
            raise ValueError("TemplateEngine supports cpu and cuda devices")
        if self.device!="cpu":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("Requested CUDA template matching without CUDA")
        if (not isinstance(angles,int) or angles<1 or not math.isfinite(resolution)
                or resolution<8 or not math.isfinite(cache_mb) or cache_mb<0):
            raise ValueError("Invalid angle count, sampling resolution or cache size")
        self.angles = angles
        self.resolution = resolution
        self.highpass = highpass
        self.workers = workers or min(8,os.cpu_count() or 1)
        self._limit = int(cache_mb*1024**2)
        self._cache = OrderedDict()
        self._bytes = 0
        self._lock = RLock()

    @property
    def cache_bytes(self):
        return self._bytes

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._bytes = 0

    def _cached(self,key,images,compute):
        key = key,tuple(map(id,images))
        item = self._cache.pop(key,None)
        if item is not None:
            refs,value,size = item
            if all(ref() is x for ref,x in zip(refs,images)):
                self._cache[key] = item
                return value
            self._bytes -= size
        value = compute()
        arrays = value if isinstance(value,tuple) else (value,)
        size = sum(a.nbytes for a in arrays)
        if size<=self._limit:
            while self._bytes+size>self._limit or len(self._cache)>=512:
                self._bytes -= self._cache.popitem(last=False)[1][2]
            self._cache[key] = (tuple(map(weakref.ref,images)),value,size)
            self._bytes += size
        return value

    def _field(self,a,shape,w):
        r = w.shape[0]//2
        hw = tuple(fft.next_fast_len(v+2*r,real=True) for v in shape)
        # Correlation output [y,x] uses padded pixels [y:y+2r+1,x:x+2r+1].
        # No wrap enters the returned valid rectangle.
        pad = tuple((r,n-v-r) for n,v in zip(hw,shape))
        x = np.pad(_resize(a,shape),pad,mode="symmetric")
        h,k = shape
        if self.device=="cpu":
            def forward(v):
                return fft.rfft2(v,s=hw,workers=self.workers)
            def back(v):
                return fft.irfft2(v,s=hw,workers=self.workers,overwrite_x=True)[:h,:k]
            filt = forward(w.astype(np.float32)).conj()
            spec = forward(x)
            mean = back(spec*filt)
            var = back(forward(x*x)*filt) - mean**2
            inv = np.zeros_like(var)
            # Avoid amplifying FFT roundoff on blank or nearly flat support.
            np.divide(1.,np.sqrt(np.maximum(var,0.)),out=inv,where=var>1.e-5*(1+mean**2))
        else:
            import torch
            x = torch.from_numpy(x).to(self.device)
            filt = torch.fft.rfft2(torch.as_tensor(w,device=self.device,dtype=x.dtype),s=hw).conj()
            spec = torch.fft.rfft2(x)
            mean = torch.fft.irfft2(spec*filt,s=hw)[:h,:k]
            var = torch.fft.irfft2(torch.fft.rfft2(x.square())*filt,s=hw)[:h,:k]-mean.square()
            inv = torch.where(var>1.e-5*(1+mean.square()),var.clamp_min(1.e-5).rsqrt(),0.)
        return spec,inv

    def _correlate(self,field,kernels):
        spec,inv = field
        h,k = inv.shape
        r = kernels.shape[-1]//2
        hw = tuple(fft.next_fast_len(v+2*r,real=True) for v in (h,k))
        if self.device=="cpu":
            response = np.full((h,k),-np.inf,np.float32)
            for kernel in kernels:
                f = fft.rfft2(kernel,s=hw,workers=self.workers)
                np.conjugate(f,out=f)
                f *= spec
                full = fft.irfft2(f,s=hw,workers=self.workers,overwrite_x=True)
                np.maximum(response,full[:h,:k],out=response)
            response *= inv
        else:
            import torch
            response = torch.full_like(inv,-torch.inf)
            block = max(1,min(8,(16*1024**2)//spec.nbytes))
            for bank in torch.from_numpy(kernels).to(self.device).split(block):
                cross = torch.fft.rfft2(bank,s=hw).conj()*spec
                full = torch.fft.irfft2(cross,s=hw)
                response = torch.maximum(response,full[:,:h,:k].amax(0))
            response = (response*inv).cpu().numpy()
        return np.clip(response,-1.,1.,out=response)

    def score(self,images,marks,field,diameter):
        """Dense float32 scores at the original image's pixel centres, in [-1,1]."""
        with self._lock:
            return self._score(images,marks,field,float(diameter))

    def _score(self,images,marks,field,d):
        target = images[field]
        if not isinstance(target,np.ndarray) or target.ndim!=2 or not target.size:
            raise ValueError("Invalid target field")
        if not math.isfinite(d) or d<2 or d>4*max(target.shape):
            raise ValueError("Invalid particle diameter")
        if any(m["kind"] not in ("positive","negative") for m in marks):
            raise ValueError("Invalid mark kind")
        if not any(m["kind"]=="positive" for m in marks):
            return np.zeros(target.shape,dtype=np.float32)
        shape,dx,dy,w = _geometry(target.shape,d,self.resolution)
        size = d,self.resolution,self.highpass
        bank_key = size,self.angles,target.shape
        def prepare(a):
            return self._cached(("prep",size),(a,),lambda:_prepared(a,*size))
        field_data = None
        def correlate(src,x,y):
            nonlocal field_data
            if field_data is None:
                field_data = self._cached(("field",size),(target,),
                    lambda:self._field(prepare(target),shape,w))
            kernels = self._cached(("templates",bank_key,x,y),(src,),
                lambda:_templates(prepare(src),x,y,dx,dy,w,self.angles))
            return self._correlate(field_data,kernels)
        def responses():
            for m in marks:
                src = images[m["field"]]
                x,y = float(m["x"]),float(m["y"])
                if (not isinstance(src,np.ndarray) or
                        src.ndim!=2 or not 0<=x<src.shape[1] or not 0<=y<src.shape[0]):
                    raise ValueError("Invalid template mark")
                yield m["kind"], self._cached(("response",bank_key,x,y),(target,src),
                                              lambda:correlate(src,x,y))
        return _combine(responses(),shape,target.shape)
