# SPDX-License-Identifier: AGPL-3.0-only
"""A few-shot oriented filter bank, ridge linking and endpoint-guided tracing.

Inputs are image pixels and training polylines only. Geometry in this module
uses x,y display pixels. The internal grid has about six samples per width.
"""
from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.linalg import solveh_banded
from scipy.special import expit

N_ANGLES = 16
ANGLES = np.arange(N_ANGLES, dtype=np.float32) * (np.pi / N_ANGLES)


def arc(points):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def resample(points, step):
    """Preserve both endpoints, evenly distribute any residual distance."""
    p = np.asarray(points, dtype=float)
    s = arc(p)
    if s[-1] < 1.e-5:
        raise ValueError('A trace needs two distinct points')
    new = np.linspace(0, s[-1], max(2, 1 + round(s[-1] / step)))
    return np.column_stack([np.interp(new, s, v) for v in p.T])


def smooth_path(points, width, anchor=None):
    """Fit a fair centreline with fixed endpoints and an optional fixed guide.

    Penalize curvature and, more strongly, rapid changes of curvature. Work
    in arc length so the smoothing scale depends on filament diameter rather
    than the number of nodes or the magnification of the viewer. One solve
    across the bend keeps the tangent continuous at the user's guide.
    """
    p = np.asarray(points, dtype=float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all():
        raise ValueError('Expected a finite path with at least two nodes.')
    if not np.isfinite(width) or width<=0:
        raise ValueError('Expected a positive filament width.')
    if anchor is not None and not 0<anchor<len(p)-1:
        raise ValueError('The guide must be inside the trace.')
    if len(p)==2:
        return p.copy()
    s = arc(p)
    if np.any(np.diff(s)<=0):
        raise ValueError('Trace nodes must be distinct.')
    # Resample the observations on an even grid. For a bent path the two
    # sides share the guide. This also handles manually placed sparse nodes.
    pins = [0,len(p)-1] if anchor is None else [0,anchor,len(p)-1]
    counts = np.maximum(1,np.rint(np.diff(s[pins])/(.35*width)).astype(int))
    t = np.r_[0.,np.concatenate([np.linspace(s[i],s[j],n+1)[1:]
                      for i,j,n in zip(pins,pins[1:],counts)])]
    fixed = np.r_[0,counts.cumsum()]
    q = np.column_stack([np.interp(t,s,v) for v in p.T])
    if len(q)<=len(fixed):
        return q
    # Bound the length scale for short, tightly bent filaments. Long traces
    # need more support to bridge weak local signal without chasing noise.
    scale = np.clip(.045*s[-1],.55*width,2.4*width)
    # Minimize ||q - observations||² + .25||q''||² + .75||q'''||² in
    # scaled arc coordinates. Each difference spans at most four neighbours,
    # so the normal matrix has only four nonzero lower diagonals.
    bands = np.zeros((4,len(q)))
    bands[0] = 1.
    rhs = np.zeros_like(q)
    stencil = np.ones((len(q),1))
    for order,weight in ((1,0.),(2,.25),(3,.75)):
        dt = (t[order:]-t[:-order])/(order*scale)
        stencil = (np.pad(stencil[1:],((0,0),(1,0))) -
                   np.pad(stencil[:-1],((0,0),(0,1))))/dt[:,None]
        if not weight or not len(dt):
            continue
        coeff = stencil.T
        diff = sum(a[:,None]*q[i:i+len(dt)] for i,a in enumerate(coeff))
        for i,a in enumerate(coeff):
            sl = slice(i,i+len(dt))
            rhs[sl] -= (weight*a)[:,None]*diff
            bands[:order-i+1,sl] += weight*a*coeff[i:]
    # Solve for displacements. The exact zero constraints stay in the system
    # during the solve, avoiding a kink from resetting a smoothed point later.
    for d in range(1,4):
        bands[d,fixed] = 0.
        bands[d,fixed[fixed>=d]-d] = 0.
    bands[0,fixed] = 1.
    rhs[fixed] = 0.
    q += solveh_banded(bands,rhs,lower=True,check_finite=False)
    q[fixed] = p[pins]
    return q


def sample(a, xy, fill=None):
    return ndi.map_coordinates(a, np.moveaxis(xy[..., ::-1], -1, 0),
                               order=1, mode='nearest' if fill is None else 'constant',
                               cval=0 if fill is None else fill)


def unit(a):
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


def normalize(p):
    return p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1.e-8)


def robust_sd(a):
    sub = a[..., ::4, ::4]
    return max(1.e-6, float(np.median(np.abs(sub - np.median(sub)))) * 1.4826)


@dataclass
class Frame:
    pixels: np.ndarray
    scale: int
    width: float
    valid: np.ndarray

    @classmethod
    def prepare(cls, image, diameter_px):
        # Pixel (0,0) is the same in both grids. Reject the rim of the carbon
        # support by local contrast, independent of sign or model predictions.
        scale = max(1, round(diameter_px/6.4))
        width = diameter_px / scale
        blur = ndi.gaussian_filter(image.astype(np.float32), .57*scale)[::scale, ::scale]
        fine = blur - ndi.gaussian_filter(blur, .85*width)
        sd = robust_sd(fine)
        rms = np.sqrt(np.maximum(0, ndi.uniform_filter(fine**2, 2*round(width)+1)))
        ok = (rms < 1.9*sd) & (rms > .38*sd)
        ok = ndi.minimum_filter(ok, 2*round(width*.4)+1)
        pixels = np.clip(fine / np.maximum(.85*sd, rms), -3., 3.)
        return cls(pixels, scale, width, ok)


def learn(frame, labels):
    """Estimate a regularized, axis- and reflection-invariant line profile.

    Average per trace first so a long trace does not dominate. Rejected lines
    provide a negative class in the same transverse coordinates as positives.
    """
    r = np.linspace(-1., 1., 33)
    examples = {'keep': [], 'junk': []}
    for label in labels:
        p = resample(label['points'], .2*frame.scale*frame.width) / frame.scale
        along = normalize(np.gradient(ndi.gaussian_filter1d(p, 1., axis=0, mode='nearest'), axis=0))
        normal = along[:, ::-1] * [-1, 1]
        patches = sample(frame.pixels, p[:, None] + normal[:, None]*r[None, :, None]*frame.width)
        examples[label['kind']].append(patches.mean(axis=0))
    if not examples['keep']:
        raise ValueError('Keep at least one training trace')
    profile = np.mean(examples['keep'], axis=0)
    if examples['junk']:
        profile -= .6 * np.mean(examples['junk'], axis=0)
    profile = ndi.gaussian_filter1d((profile + profile[::-1])*.5, 1.)
    profile -= profile.mean()
    # Width prior stabilizes single-example fits. Polarity comes from the data.
    prior = np.exp(-.5*(r/.19)**2)
    prior -= prior.mean()
    profile += (.33 if profile @ prior >= 0 else -.33)*prior
    return taper(profile)


def prior_profile():
    """Fixed dark-line baseline. It also works before the first fit."""
    r = np.linspace(-1., 1., 33)
    profile = -np.exp(-.5*(r/.19)**2)
    return taper(profile - profile.mean())


def taper(profile):
    r = np.linspace(-1., 1., len(profile))
    profile *= np.exp(-.5*(r/.57)**4)
    profile -= profile.sum()/np.exp(-.5*(r/.55)**4).sum()*np.exp(-.5*(r/.55)**4)
    return normalize(profile)


def kernels(profile, width):
    k = int(np.ceil(1.55 * width))
    y, x = np.mgrid[-k:k+1, -k:k+1] / width
    dx, dy = unit(ANGLES).T[:, :, None, None]
    u, v = dx*x + dy*y, dy*x - dx*y
    value = np.interp(v, np.linspace(-1, 1, len(profile)), profile, left=0., right=0.)
    value *= np.exp(-.5*(u/.60)**2)
    value -= value.mean(axis=(1, 2), keepdims=True)
    value /= np.linalg.norm(value, axis=(1, 2), keepdims=True)
    return value.astype('float32')


@dataclass
class Ridge:
    score: np.ndarray
    angle: np.ndarray
    scale: int
    width: float
    pixels: np.ndarray | None = None


@torch.inference_mode()
def detect(frame, profile):
    weights = torch.from_numpy(kernels(profile, frame.width))[:, None]
    x = torch.from_numpy(frame.pixels)[None, None]
    y = torch.nn.functional.conv2d(x, weights, padding=weights.shape[-1]//2)[0].numpy()
    y /= robust_sd(y)
    # One parabolic interpolation per pixel, with angles periodic modulo pi.
    idx = y.argmax(0)
    row = np.arange(y.shape[1])[:, None]
    col = np.arange(y.shape[2])
    peak = y[idx, row, col]
    l, r = y[idx-1, row, col], y[(idx+1)%N_ANGLES, row, col]
    offset = .5*(r-l) / np.maximum(2*peak-l-r, 1.e-5)
    theta = ANGLES[idx] + offset*(np.pi/N_ANGLES)
    score = np.where(frame.valid, peak+.25*offset*(r-l), -1.)
    return Ridge(score, theta, frame.scale, frame.width)


def _bend_strip(start, stop, bend, width):
    """Uniform arc samples and tangents of the same quadratic as the browser.

    The dragged position is an interpolation constraint at t=1/2. Sample
    the two halves separately so its index is exact for asymmetric curves.
    """
    delta = stop-start
    bow = bend-(start+stop)*.5
    if min(np.linalg.norm(bend-start),np.linalg.norm(bend-stop)) < .20*width:
        raise ValueError('Place the bend farther from both endpoints.')
    def curve(t):
        return start+t[:,None]*delta+4*(t*(1-t))[:,None]*bow
    # A collinear control point outside the useful interval can double back.
    u = np.clip(-np.dot(delta,bow)/max(np.dot(bow,bow),1.e-12),-4,4)
    if np.linalg.norm(delta+u*bow)<.1*width:
        raise ValueError('Move the bend toward the middle of the filament.')
    samples = []
    for a in (0.,.5):
        dense = np.linspace(a,a+.5,257)
        distance = arc(curve(dense))
        count = max(2,round(distance[-1]/(.29*width)))
        samples.append(np.interp(np.linspace(0,distance[-1],count+1),distance,dense))
    anchor = len(samples[0])-1
    t = np.r_[samples[0],samples[1][1:]]
    base = curve(t)
    base[0],base[anchor],base[-1] = start,bend,stop
    axis = normalize(delta+4*(1-2*t[:,None])*bow)
    normal = axis[:,::-1]*[-1,1]
    return base,normal,axis,anchor


def follow(ridge, endpoints, bend=None):
    """Live wire in a straight or curved strip with a second-order path cost.

    Optimize offsets and slopes jointly by dynamic programming. The curve must
    pass exactly through each click. No reference trace enters the calculation.
    """
    start, stop = np.asarray(endpoints, dtype=float) / ridge.scale
    delta = stop-start
    length = np.linalg.norm(delta)
    w = ridge.width
    if length < .5*w:
        raise ValueError('Choose endpoints at least half a diameter apart.')
    if bend is None:
        axis = delta/length
        perp = axis[::-1]*[-1, 1]
        n = max(2, round(length/(.29*w)))
        step = length/n
        radius = min(72, max(4, round(n*.68)))
        base = np.linspace(start, stop, n+1)
        angle = np.arctan2(axis[1],axis[0])
        anchor = None
    else:
        guide = np.asarray(bend,dtype=float)/ridge.scale
        if guide.shape!=(2,) or not np.isfinite(guide).all():
            raise ValueError('Choose a finite bend point.')
        base,normal,axis,anchor = _bend_strip(start,stop,guide,w)
        n = len(base)-1
        step = arc(base)[-1]/n
        # The model can snap the guide to nearby ridges. Restrict the search
        # to a local band, even for long traces passing other filaments.
        radius = max(2,min(9,round(n*.5)))
        perp = normal[:,None,:]
        angle = np.arctan2(axis[:,1],axis[:,0])[:,None,None]
    lanes = np.arange(-radius, radius+1)
    offset = lanes*.5*step
    grid = base[:,None] + offset[None, :, None]*perp
    response = sample(ridge.score, grid, -10000.)
    local = ndi.map_coordinates(ridge.angle, grid.T[::-1], order=0, mode='nearest').T
    slopes = np.arange(-3, 4)
    heading = angle + np.arctan(slopes*.5)
    align = np.cos(local[..., None]-heading)**2
    score = np.minimum(4., response)[..., None] + 1.25*align
    score -= (.06*slopes**2 + (.08 if bend is None else .65)*(offset[:, None]/w)**2)
    # On long spans discourage switching between adjacent, unrelated ridges
    # before fitting the continuous path. Tight, short bends retain freedom.
    turn = (.42+.65*np.clip((n-32)/48,0.,1.))*(slopes[:, None]-slopes)**2
    prev = np.full((len(lanes), len(slopes)), -1.e9)
    prev[radius] = 0
    back = np.empty((n+1, *prev.shape), 'int8')
    src = (lanes[:, None]+radius)-slopes
    valid = (src>=0) & (src<len(lanes))
    src = src.clip(0, len(lanes)-1)
    for i in range(1, n+1):
        cost = prev[src]-turn
        back[i] = cost.argmax(-1)
        prev = np.where(valid, score[i]+cost.max(-1), -1.e9)
        if i==anchor:
            prev[lanes!=0] = -1.e9
    lane, k = radius, prev[radius].argmax()
    path = [stop]
    for i in range(n, 0, -1):
        k, lane = back[i, lane, k], lane-slopes[k]
        path.append(grid[i-1, lane])
    if anchor is not None:
        # Smooth only normal displacement so the intended bend survives on
        # faint sections. Keep the clicked point exact through resampling.
        shift = np.sum((np.array(path[::-1])-base)*normal,axis=1)
        shift = ndi.gaussian_filter1d(shift,.85,mode='nearest')
        shift[[0,anchor,-1]] = 0.
        p = base+normal*shift[:,None]
        p = smooth_path(p,w,anchor)
        mid = np.argmin(np.linalg.norm(p-guide,axis=1))
        left = resample(p[:mid+1],.5*w)
        right = resample(p[mid:],.5*w)
        p = np.vstack((left,right[1:]))*ridge.scale
        p[0],p[len(left)-1],p[-1] = endpoints[0],bend,endpoints[1]
        return p
    p = ndi.gaussian_filter1d(np.array(path[::-1]), .85, axis=0, mode='nearest')
    p[0], p[-1] = start, stop
    p = resample(smooth_path(p,w), .5*w) * ridge.scale
    p[0], p[-1] = endpoints
    return p


def grow(ridge, start, tangent):
    # Advance all seeds together. At each step maximize image evidence
    # perpendicular to the current heading and discourage sharp turns.
    w = ridge.width
    offsets = np.linspace(-.30, .30, 7, dtype=np.float32)
    pos, direction = start, tangent
    ids = np.arange(len(pos))
    tracks = []
    for _ in range(100):
        normal = direction[:, ::-1] * np.array([-1., 1.], 'f')
        xy = pos[:, None] + w*(.42*direction[:, None] + normal[:, None]*offsets[None,:,None])
        strength = sample(ridge.score, xy, -10)
        # Never interpolate raw angles across the 0/pi branch cut.
        iy, ix = np.rint(xy).astype(int).transpose(2,0,1)[::-1]
        a = ridge.angle[iy.clip(0,ridge.angle.shape[0]-1), ix.clip(0,ridge.angle.shape[1]-1)]
        v = unit(a)
        cos = (v * direction[:, None]).sum(-1)
        value = strength - 2.4*(1-abs(cos)) - 4.*offsets**2
        best = value.argmax(1)
        take = np.flatnonzero(value[np.arange(len(ids)), best] >= 1.70)
        if not len(take):
            break
        pick = take, best[take]
        ids = ids[take]
        new = xy[pick]
        direction = normalize(.24*direction[take] + .54*v[pick]*np.sign(cos[pick])[:,None]
                              + .22*normalize(new-pos[take]))
        pos = new
        tracks.append((ids,pos,strength[pick]))
    if not tracks:
        return np.zeros((len(start), 0, 3))
    out = np.zeros((len(start), len(tracks), 3), dtype='f')
    for j,(idx,p,s) in enumerate(tracks):
        out[idx,j,:2], out[idx,j,2] = p, s
    return out


def trace(ridge, spacing_px):
    """Make high-to-low scoring distinct paths from local response peaks."""
    a = ridge.score
    w = ridge.width
    mask = (a >= 2.30) & (ndi.maximum_filter(a, 2*round(.50*w)+1)==a)
    y, x = np.where(mask)
    if not len(x):
        return []
    start = np.stack([x, y], axis=-1).astype('f')
    direction = unit(ridge.angle[y,x])
    fwd = grow(ridge, start, direction)
    rev = grow(ridge, start, -direction)
    tracks = np.concatenate([rev[:,::-1], np.c_[start,a[y,x]][:,None], fwd], axis=1)
    count = np.sum(tracks[:,:,2]>0, axis=1)
    mean = np.sum(tracks[:,:,2], axis=1)/count
    quality = mean + .24*np.log(count/11.)
    occupied = np.zeros_like(a, bool)
    dy, dx = np.mgrid[-round(w*.56):round(w*.56)+1, -round(w*.56):round(w*.56)+1]
    inside = dx**2 + dy**2 <= (.52*w)**2
    dx, dy = dx[inside], dy[inside]
    result = []
    for i in np.argsort(-quality, kind='stable'):
        if count[i]<10:
            continue
        p = tracks[i,tracks[i,:,2]>0,:2]
        ix, iy = p.round().astype(int).T
        if occupied[iy,ix].mean() > .22:
            continue
        p = ndi.gaussian_filter1d(p, .82, axis=0, mode='nearest')
        # Reject closed loops and sharp reversals.
        if arc(p)[-1] < 3.65*w or np.linalg.norm(p[-1]-p[0]) < .60*arc(p)[-1]:
            continue
        occupied[(iy[:,None]+dy).clip(0,a.shape[0]-1), (ix[:,None]+dx).clip(0,a.shape[1]-1)] = True
        points = resample(p*ridge.scale, spacing_px).round(4)
        # Discount abrupt changes of curvature. A sustained bend is fine.
        steps = np.diff(points,axis=0)
        heading = np.unwrap(np.arctan2(steps[:,1],steps[:,0]))
        jitter = np.mean(abs(np.diff(heading,2))) if len(steps)>2 else 0.
        score = expit((quality[i]-2.65)*4. + 10.*(.10-jitter))
        result.append(dict(id=f'path-{i}',points=points.tolist(),score=round(float(score),6)))
    return result
