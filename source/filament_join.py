# SPDX-License-Identifier: AGPL-3.0-only
"""Reversible, image-supported assembly of YOLO centreline fragments.

All internal distances are in units of one filament width. Coordinates entering
and leaving join_fragments are on the original picker image, as in trace().
"""
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import solveh_banded

from filament_model import arc, normalize, resample, sample

RECIPE = 'backbone-v1'


def settings(value=None):
    result = dict(enabled=False, max_gap=10., stiffness=1.)
    if value is None:
        return result
    if not isinstance(value, dict) or value.keys()-result.keys()-{'ignore_rejections'}:
        raise ValueError('Invalid join settings')
    result.update(value)
    if type(result['enabled']) is not bool:
        raise ValueError('Join fragments must be on or off')
    if type(result.get('ignore_rejections',False)) is not bool:
        raise ValueError('Choose whether rejected paths should block joins')
    # Preserve compatibility with earlier journals in the default mode.
    if not result.get('ignore_rejections'):
        result.pop('ignore_rejections',None)
    for name,lo,hi in [('max_gap',.5,16.),('stiffness',.25,4.)]:
        v = result[name]
        if type(v) not in (int, float) or not lo<=v<=hi:
            raise ValueError(f'Choose {name} between {lo:g} and {hi:g}')
        result[name] = float(v)
    return result


@dataclass
class Link:
    # Each end is encoded as 2 * fragment index + side (0 first, 1 last).
    ends: tuple
    cuts: tuple
    curve: np.ndarray
    weight: float


def _backbone(a, b, stiffness):
    """Fit both flanks at once, estimating where each stops following the body.

    Use the interior chord as a local coordinate frame. The loss is Cauchy
    with scale 0.25 widths. A strong but hooked tip should have little leverage
    on the predicted continuation, even if its local confidence is high.
    """
    mid = .5*(b.mean(0)+a.mean(0))
    direction = normalize(b.mean(0)-a.mean(0))
    basis = np.stack((direction, [-direction[1],direction[0]]))
    x,y = ((np.concatenate([a,b])-mid) @ basis.T).T
    n = len(a)
    if x[n] < x[n-1]-.3:
        return
    # Normal equations are well conditioned on these short, scaled intervals.
    model = np.stack((x*x,x,np.ones_like(x)),axis=1)
    # Start with the interiors. The same residual can be a genuine bend
    # in the body or an unreliable observation at the edge of a detection.
    prior = np.ones_like(x)
    prior[n-2:n+2] = [.65,.35,.35,.65]
    weight = prior
    penalty = np.diag([12.*stiffness, 1.e-4, 1.e-5])
    for _ in range(10):
        weighted = model.T*weight
        beta = np.linalg.solve(weighted@model+penalty, weighted@y)
        residual = y-model@beta
        weight = prior/(1.+(residual/.25)**2)
    if abs(2*beta[0]) > .18/math.sqrt(stiffness):
        return
    # Retain both a substantial body and a supported anchor on each side.
    # Suppress a chance return to the centreline after a deflection.
    cuts = []
    tol = .32/stiffness**.15
    for error in (residual[:n], residual[n:][::-1]):
        close = np.abs(error)<tol
        if close.mean() < .57 or np.median(abs(error)) > .20/stiffness**.15:
            return
        valid = np.flatnonzero(close[:-1] & close[1:])+1
        if not len(valid):
            return
        cut = len(error)-1-int(valid[-1])
        if cut>.40*len(error):
            return
        cuts.append(cut)
    lo,hi = x[n-1-cuts[0]],x[n+cuts[1]]
    if hi-lo < .06:
        return
    u = np.linspace(lo,hi,max(5,1+math.ceil(6*(hi-lo))))
    bridge = mid+np.stack((u,np.polyval(beta,u)),axis=1)@basis
    # Check agreement with the stable pieces, independently of the endpoints.
    for part,tangent in ((a[:n-cuts[0]],bridge[1]-bridge[0]),
                         (b[cuts[1]:],bridge[-1]-bridge[-2])):
        if len(part)<4 or normalize(part[-1]-part[0])@normalize(tangent)<.76:
            return
    return cuts,bridge,float(np.mean(weight))


def _evidence(ridge, curve, reject):
    """Integrate the predicted ridge and orientation, plus image contrast.

    Check the entire interval, including any space left by trimmed hooks.
    Direction comparisons are axial, so a reversed path is equivalent.
    """
    grid = curve*ridge.width
    if reject is not None and np.any(reject.query(curve)[0] < .35):
        return
    score = sample(ridge.score,grid,-1.)
    ix,iy = np.rint(grid).astype(int).T
    if (not np.isfinite(score).all() or score.min()<0.
            or np.any(ridge.score[iy,ix]<0.)):
        return
    v = normalize(np.gradient(curve,axis=0))
    # Interpolate doubled angles only inside the small local patch.
    x,y = np.maximum(0,np.floor(grid.min(0)).astype(int)-1)
    x1,y1 = np.ceil(grid.max(0)).astype(int)+2
    angle = 2*ridge.angle[y:y1,x:x1]
    local = grid-[x,y]
    u = sample(np.cos(angle),local)
    w = sample(np.sin(angle),local)
    agree = (v[:,0]**2-v[:,1]**2)*u + 2*v[:,0]*v[:,1]*w
    aligned = agree>=.5
    supported = aligned & (score>=1.55)
    # Weak steps are allowed, a sustained absence of evidence is not.
    length = arc(curve)[-1]
    strength = np.minimum(4.,score).mean()
    if not np.isfinite(agree).all():
        return
    contrast = 0.
    image_support = False
    if getattr(ridge,'pixels',None) is not None:
        normal = v[:,::-1]*[-1.,1.]*ridge.width
        # Require consistent contrast along the axis for the short-gap
        # exception. Use both sides of the ridge and allow inverted images.
        side = sample(ridge.pixels,grid[:,None]+normal[:,None]*np.array(
            [-.62,-.45,0.,.45,.62])[None,:,None])
        delta = .25*(side[:,0]+side[:,1]+side[:,3]+side[:,4])-side[:,2]
        contrast = abs(float(np.mean(delta)))
        if not np.isfinite(contrast):
            return
        image_support = contrast>.40 and max((delta>0).mean(),(delta<0).mean())>=.70
    network = (strength>=1.63 and aligned.mean()>=.61 and
               supported.mean()>=.39 and agree.mean()>=.36)
    # Over very short intervals a hooked tip can bias the direction map.
    # Allow an image-supported repair only with residual network evidence.
    if not network and not (length<=2.4 and image_support and strength>=1.35 and
                            agree.mean()>.18 and aligned.mean()>=.25):
        return
    confirmed = np.flatnonzero(supported)
    if np.diff(np.r_[0,confirmed,len(score)-1]).max()*length/(len(score)-1)>2.4:
        return
    return float(.55*strength+.7*agree.mean()+.45*supported.mean()
                 +.25*np.clip(contrast,-1.,1.))


def _candidates(paths, ridge, options, rejected, reject):
    """Spatial and directional screening before the more costly joint fits."""
    max_gap = options['max_gap']+1.e-8
    stiffness = options['stiffness']
    ends,axes,bodies,indices = [],[],[],[]
    for index,p in enumerate(paths):
        if len(p)<5:
            continue
        if any((tree.query(p)[0]<.3).sum()>=.5*min((tree.n+1)/2,len(p)) for tree in rejected):
            continue
        for side in (0,1):
            # Each local window runs outward. Estimate direction well behind
            # the tip so the initial search also tolerates terminal hooks.
            body = (p if side else p[::-1])[-22:]
            k = max(1,len(body)//5)
            axes.append(normalize(body[-1-k]-body[k]))
            bodies.append(body)
            ends.append(body[-1])
            indices.append(2*index+side)
    if len(ends)<2:
        return []
    # A long proposed gap can contain another, already detected fragment.
    # Keep real crossings, but never leap over an aligned piece of backbone.
    owners = np.repeat(np.arange(len(paths)),[len(p) for p in paths])
    observed = cKDTree(np.concatenate(paths))
    axes,indices = np.asarray(axes),np.array(indices)
    centres = np.array([body.mean(0) for body in bodies])
    i,j = cKDTree(ends).query_pairs(max_gap, output_type='ndarray').T
    direction = normalize(centres[j]-centres[i])
    good = ((indices[i]//2!=indices[j]//2) &
            ((axes[i]*direction).sum(1)>.68) & ((axes[j]*direction).sum(1)<-.68))
    proposals = []
    for l,r in zip(i[good],j[good]):
        a,b = bodies[l],bodies[r]
        # Long curves can change their curvature within the full window.
        # Retry with six diameters of backbone, never just the final tangent.
        windows = [22,13] if max(len(a),len(b))>13 else [22]
        for window in windows:
            candidate = _backbone(a[-window:],b[-window:][::-1],stiffness)
            if candidate is None:
                continue
            cuts,curve,consensus = candidate
            length = arc(curve)[-1]
            if length>max_gap:
                continue
            signal = _evidence(ridge,curve,reject)
            if signal is None:
                continue
            dist,nearest = observed.query(curve)
            foreign = (dist<.37) & (owners[nearest]!=indices[l]//2) & (owners[nearest]!=indices[r]//2)
            if foreign.sum()*length/(len(curve)-1)>1.25:
                break
            quality = signal + consensus - .10*length - .025*sum(cuts)
            proposals.append(Link((int(indices[l]),int(indices[r])),tuple(cuts),curve,quality))
            break
    return proposals


def _match(paths, proposals):
    """Conservative mutual matches. Abstain at forks and break cycles."""
    choices = {}
    for link in proposals:
        for end in link.ends:
            choices.setdefault(end,[]).append(link)
    best = {}
    for end, links in choices.items():
        links.sort(key=lambda v: -v.weight)
        if len(links)==1 or links[0].weight-links[1].weight>.12:
            best[end] = links[0]
    parent = list(range(len(paths)))

    def root(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cuts, matches, bridges = {}, {}, []
    for link in sorted(proposals,key=lambda v: (-v.weight,tuple(v.curve.mean(0)))):
        if any(best.get(end) is not link for end in link.ends):
            continue
        i,j = link.ends
        a,b = root(i//2),root(j//2)
        if a==b:
            continue
        if any(len(paths[e//2])-cuts.get(e^1,0)-c<4 for e,c in zip(link.ends,link.cuts)):
            continue
        # Do not cross another inferred bridge. Real crossings with an
        # observed trace are evaluated using the image and direction map.
        if any(tree.query(link.curve,distance_upper_bound=.32)[0].min()<.32
               for tree in bridges):
            continue
        bridges.append(cKDTree(link.curve))
        parent[a] = b
        for end,cut in zip(link.ends,link.cuts):
            matches[end] = link
            cuts[end] = cut
    return matches, cuts


def _consensus(p, spans, stiffness):
    """Joint robust fit in arc length, with less leverage for inferred gaps.

    A single quadratic would force long S-shaped filaments to straighten.
    Penalize second and third differences instead, in physical width units.
    The banded system is linear in the length of the assembled path.
    """
    s = arc(p)
    t = np.linspace(0,s[-1],max(5,1+round(s[-1]/.25)))
    data = np.column_stack([np.interp(t,s,v) for v in p.T])
    trust = np.ones(len(t))
    for lo,hi in spans:
        trust[(s[lo]<t)&(t<s[hi])] = .25
    bands = np.zeros((4,len(t)))
    for d,coeff in ((2,.95),(3,.60)):
        stencil = np.diff(np.eye(d+1),n=d,axis=0)[0]
        scale = coeff*stiffness/t[1]**(2*d)
        for j,x in enumerate(stencil):
            bands[:d-j+1,j:j+len(t)-d] += (scale*x*stencil[j:])[:,None]
    weights = trust.copy()
    for _ in range(4):
        system = bands.copy()
        system[0] += weights
        fit = solveh_banded(system, weights[:,None]*data, lower=True, check_finite=False)
        weights = trust/(1.+np.sum((fit-data)**2,axis=1)/.25**2)
    return np.column_stack([np.interp(s,t,v) for v in fit.T])


def _assemble(start, paths, traces, matches, cuts, ridge, step, options, reject, keep_curve):
    """Walk one non-branching component. Preserve original IDs as provenance."""
    end = start
    indices, chain, spans, transitions = [], [], [], []
    while True:
        indices.append(end//2)
        p = paths[end//2][::-1 if end%2 else 1]
        p = p[cuts.get(end,0):len(p)-cuts.get(end^1,0)]
        chain.extend(p)
        end ^= 1
        if end not in matches:
            break
        link = matches[end]
        forward = end==link.ends[0]
        end = link.ends[1 if forward else 0]
        transitions.append(end)
        spans.append((len(chain)-1,len(chain)+len(link.curve)-2))
        chain.extend(link.curve[1:-1] if forward else link.curve[-2:0:-1])
    fit = _consensus(np.array(chain),spans,options['stiffness'])
    limit = (np.array(ridge.score.shape[::-1])-1)/ridge.width
    if (fit<0).any() or (fit>limit).any() or not np.isfinite(fit).all():
        return indices,None,None
    bridges = []
    width = ridge.width*ridge.scale
    for (lo,hi),entry in zip(spans,transitions,strict=True):
        curve = fit[lo:hi+1]
        if arc(curve)[-1] > options['max_gap']+1.e-8 or _evidence(ridge,curve,reject) is None:
            return indices,None,entry
        bridges.append((width*curve).round(4).tolist())
    curve = width*fit
    points = resample(curve,step).round(4)
    if (len(points)>2048 or arc(points)[-1]>2047*step or
            np.linalg.norm(points[0]-points[-1])<.1*width or
            np.any(np.linalg.norm(np.diff(points,axis=0),axis=1)<1.e-4)):
        return indices,None,None
    members = [traces[i]['id'] for i in indices]
    digest = hashlib.sha256(json.dumps([RECIPE,members,points.tolist()]).encode()).hexdigest()
    trace = dict(id='joined-'+digest[:20],points=points.tolist(),members=members,
                 bridges=bridges,score=min(traces[i]['score'] for i in indices))
    if keep_curve:
        trace['curve'] = curve
    return indices,trace,None


def join_fragments(traces, ridge, spacing_px, options, *, blocked=(), keep_curve=False):
    """Partition score-passing predictions into chains before length filtering.

    Inputs are never modified. No new path is seeded, and no free end is
    extended. Explicit rejections may block both a member and a gap.
    """
    options = settings(options)
    traces = list(traces)
    if not options['enabled'] or len(traces)<2:
        return traces
    width = ridge.width*ridge.scale
    if not (np.isfinite(width) and width>0 and np.isfinite(spacing_px) and spacing_px>0):
        raise ValueError('Invalid filament width or spacing')
    paths = [np.asarray(t['points'],float)/width for t in traces]
    if not .44<=spacing_px/width<=.56:
        paths = [resample(p,.5) for p in paths]
    rejected = [cKDTree(resample(np.asarray(p)/width,.25)) for p in blocked]
    reject = cKDTree(np.concatenate([t.data for t in rejected])) if rejected else None
    proposals = _candidates(paths,ridge,options,rejected,reject)
    if not proposals:
        return traces
    matches,cuts = _match(paths,proposals)
    seen,merged = set(),{}
    starts = [e^1 for e in matches if e^1 not in matches]
    pending = sorted(starts,key=lambda e:tuple(paths[e//2][-1 if e%2 else 0]),reverse=True)
    while pending:
        end = pending.pop()
        if end//2 in seen or (end^1) not in matches:
            continue
        indices,trace,failed = _assemble(end,paths,traces,matches,cuts,ridge,spacing_px,options,reject,keep_curve)
        if failed is not None:
            # Reject only the invalid gap, then refit the surviving pieces.
            for e in matches[failed].ends:
                del matches[e],cuts[e]
            pending.extend((end,failed))
            continue
        seen.update(indices)
        if trace:
            merged.update(dict.fromkeys(indices))
            merged[min(indices)] = trace
    return [merged.get(i,t) for i,t in enumerate(traces) if i not in merged or merged[i] is not None]
