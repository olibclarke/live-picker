# SPDX-License-Identifier: AGPL-3.0-only
"""Field-local agreement between predicted and reference filament polylines.

Coverage is the fraction of reference arclength within one quarter diameter
of a prediction whose undirected tangent differs by at most 30 degrees.
Support reverses the roles. Both use exact unions of edge intervals, counting
each part of the source once. Proximity scores drop the orientation test.

Recovery requires one prediction covering at least half a reference trace.
A fragment flag requires at least 10% of the reference length covered beyond
the best single prediction. Reversing that test flags possible false joins.
These describe agreement with the available references, which can be incomplete.

Segment centres are sampled at the requested spacing with equal end margins.
Their one-to-one matches use the same distance and angle thresholds, maximizing
count and then minimizing total distance. All reported lengths are in Å.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree


# Include points on the boundary after coordinate transforms and interpolation.
_EPS = 1e-10


@dataclass
class _Paths:
    lengths: np.ndarray   # per trace
    owner: np.ndarray     # trace index per edge
    start: np.ndarray     # arclength at the start of each edge
    size: np.ndarray
    a: np.ndarray         # xy at the start of each edge
    unit: np.ndarray
    centres: np.ndarray
    directions: np.ndarray


def _paths(traces, psize, spacing):
    ids = set()
    lengths, owner, start, size, a, unit, centres, directions = ([] for _ in range(8))
    for i, trace in enumerate(traces):
        identifier = trace["id"]
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("Each trace in a set requires a distinct nonempty string id")
        ids.add(identifier)
        xy = np.asarray(trace["points"], dtype=float)*psize
        if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
            raise ValueError("Expected finite 2D trace vertices")
        # Repeated vertices have no length or tangent.
        xy = xy[np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)]]
        if len(xy) < 2:
            raise ValueError("A trace needs at least two distinct vertices")
        delta = np.diff(xy, axis=0)
        edges = np.hypot(*delta.T)
        arc = np.r_[0., np.cumsum(edges)]
        length = arc[-1]
        if not math.isfinite(length) or np.any(np.diff(arc) <= 0):
            raise ValueError("Invalid trace arclength")
        tangent = delta/edges[:, None]
        lengths.append(length)
        owner.extend([i]*len(edges))
        start.extend(arc[:-1])
        size.extend(edges)
        a.extend(xy[:-1])
        unit.extend(tangent)

        def at(s):
            return np.column_stack([np.interp(s, arc, axis) for axis in xy.T])

        steps = math.floor(length/spacing+1e-12)
        s = length/2 + spacing*(np.arange(steps+1)-steps/2)
        centres.extend(at(s))
        # A centred secant is insensitive to which way a corner was traced.
        chord = at(s+spacing/2)-at(s-spacing/2)
        norm = np.hypot(*chord.T)
        fallback = tangent[np.searchsorted(arc[1:], s).clip(max=len(edges)-1)]
        directions.extend(np.divide(chord, norm[:, None], out=fallback, where=norm[:, None] > 0))
    return _Paths(np.asarray(lengths), np.asarray(owner, dtype=int), np.asarray(start),
                  np.asarray(size), *(np.asarray(v).reshape(-1, 2) for v in (a,unit,centres,directions)))


def _dot(u, v):
    return np.einsum("ij,ij->i", u, v)


def _cross(u, v):
    return u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]


def _angles(u, v):
    return np.degrees(np.arctan2(np.abs(_cross(u, v)), np.abs(_dot(u, v))))


def _candidates(p, r, radius):
    """Screen edge pairs using circumscribed discs, then axis-aligned boxes."""
    dp = .5*p.size[:, None]*p.unit
    dr = .5*r.size[:, None]*r.unit
    c, d = p.a+dp, r.a+dr
    limit = radius+.5*(p.size.max(initial=0)+r.size.max(initial=0))
    pairs = cKDTree(c).sparse_distance_matrix(cKDTree(d), limit, output_type="coo_matrix")
    i, j = pairs.row, pairs.col
    keep = np.all(np.abs(c[i]-d[j]) <= radius+np.abs(dp[i])+np.abs(dr[j]), axis=1)
    return i[keep], j[keep]


def _band(offset, slope, low, high):
    """Values of t satisfying low <= offset + slope*t <= high."""
    parallel = np.abs(slope) < 1e-14
    inside = (offset >= low-_EPS*abs(low)) & (offset <= high+_EPS*abs(high))
    div = np.where(parallel, 1., slope)
    a, b = (low-offset)/div, (high-offset)/div
    lo = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(a,b))
    hi = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(a,b))
    return lo, hi


def _intervals(p, r, i, j, radius):
    """Intersect each source edge with the capsule around its partner edge."""
    u, v = p.unit[i], r.unit[j]
    delta = p.a[i]-r.a[j]
    length = r.size[j]
    a, b = _band(_dot(delta, v), _dot(u, v), 0., length)
    c, d = _band(_cross(delta, v), _cross(u, v), -radius, radius)
    lo, hi = np.maximum(a,c), np.minimum(b,d)
    empty = lo > hi
    lo[empty], hi[empty] = np.inf, -np.inf
    # A capsule is convex, so the rectangle and the two end discs intersect
    # the line in a single interval whenever any intersection exists.
    for offset in (delta, delta-length[:, None]*v):
        centre = -_dot(offset, u)
        width2 = radius**2-_cross(offset, u)**2
        width2[np.abs(width2) <= _EPS*radius**2] = 0.
        half = np.sqrt(np.maximum(width2, 0.))
        lo = np.where(width2 >= 0, np.minimum(lo, centre-half), lo)
        hi = np.where(width2 >= 0, np.maximum(hi, centre+half), hi)
    return p.start[i]+np.maximum(0., lo), p.start[i]+np.minimum(p.size[i], hi)


def _unions(groups, lo, hi):
    """Union lengths by group. All intervals must have strictly positive length."""
    if not len(groups):
        return groups, lo
    order = np.lexsort((lo, groups))
    groups, lo, hi = groups[order], lo[order], hi[order]
    cuts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1], True])
    lengths = []
    for start, end in zip(cuts, cuts[1:]):
        right = np.maximum.accumulate(hi[start:end])
        lengths.append((right-np.maximum(lo[start:end], np.r_[0., right[:-1]])).sum())
    return groups[cuts[:-1]], np.asarray(lengths)


def _lengths(p, r, i, j, aligned, radius):
    lo, hi = _intervals(p, r, i, j, radius)
    src, dst = p.owner[i], r.owner[j]
    keep = hi > lo

    def totals(mask):
        ids, lengths = _unions(src[mask], lo[mask], hi[mask])
        result = np.zeros(len(p.lengths))
        result[ids] = np.minimum(lengths, p.lengths[ids])
        return result

    near = totals(keep)
    keep &= aligned
    covered = totals(keep)
    # A second union per pair distinguishes a single long recovery from
    # several fragments, without counting duplicate coverage as a split.
    best = np.zeros(len(p.lengths))
    if keep.any():
        n = len(r.lengths)
        ids, lengths = _unions(src[keep]*n+dst[keep], lo[keep], hi[keep])
        np.maximum.at(best, ids//n, lengths)
    recovered = np.count_nonzero(best >= (.5-1e-12)*p.lengths)
    splits = np.count_nonzero(covered-best >= (.1-1e-12)*p.lengths)
    return float(covered.sum()), float(near.sum()), int(recovered), int(splits)


def _segments(p, r, radius):
    n, m = len(p.centres), len(r.centres)
    neighbours = cKDTree(p.centres).sparse_distance_matrix(
        cKDTree(r.centres), radius, output_type="coo_matrix")
    i, j = neighbours.row, neighbours.col
    valid = _angles(p.directions[i], r.directions[j]) <= 30.+_EPS
    if not valid.any():
        return [], []
    # Each prediction can take a private dummy. An extra dummy costs more
    # than every possible change in the sum of normalized distances.
    dummy = np.arange(n)
    weights = 1.+np.r_[neighbours.data[valid]/radius, np.full(n, n+1.)]
    graph = csr_matrix((weights, (np.r_[i[valid],dummy], np.r_[j[valid],m+dummy])),
                       shape=(n,m+n))
    i, j = min_weight_full_bipartite_matching(graph)
    i, j = i[j<m], j[j<m]
    return (np.hypot(*(p.centres[i]-r.centres[j]).T).tolist(),
            _angles(p.directions[i], r.directions[j]).tolist())


def _ratio(a, b):
    return a/b if b else None


def _f1(a, b):
    if a is None and b is None:
        return None
    return 2*a*b/(a+b) if a and b else 0.


def aggregate(rows):
    """Pool additive measurements and all matched errors over independent fields."""
    rows = list(rows)
    out = {k: sum(row[k] for row in rows) for k in (
        "pred_traces","ref_traces","recovered_traces","fragmented_traces",
        "false_joins","pred_segments","ref_segments")}
    for side in ("pred","ref"):
        for k in (f"{side}_length_A", f"covered_{side}_A", f"near_{side}_A"):
            out[k] = math.fsum(row[k] for row in rows)
    for prefix, key in (("", "covered"), ("proximity_", "near")):
        a = out[prefix+"coverage"] = _ratio(out[key+"_ref_A"], out["ref_length_A"])
        b = out[prefix+"support"] = _ratio(out[key+"_pred_A"], out["pred_length_A"])
        out[prefix+"f1"] = _f1(a,b)
    for values, name in (("errors_A","error_A"),("angles_deg","angle_deg")):
        data = out[values] = [value for row in rows for value in row[values]]
        median, p95 = np.percentile(data, [50,95]).tolist() if data else (None,None)
        out["median_"+name], out["p95_"+name] = median, p95
    n = out["matched_segments"] = len(out["errors_A"])
    out["segment_recall"] = _ratio(n, out["ref_segments"])
    out["segment_precision"] = _ratio(n, out["pred_segments"])
    out["segment_f1"] = _ratio(2*n, out["ref_segments"]+out["pred_segments"])
    out["trace_recall"] = _ratio(out["recovered_traces"], out["ref_traces"])
    return out


def compare(pred, refs, *, psize, diameter, spacing):
    """Score one field of {'id': str, 'points': [[x,y],...]} traces in binned pixels.

    psize is Å per binned pixel. diameter and spacing are in Å. Undefined
    ratios and errors are None. Keep errors_A and angles_deg for exact pooling.
    """
    psize, diameter, spacing = map(float, (psize,diameter,spacing))
    if not all(math.isfinite(v) and v>0 for v in (psize,diameter,spacing)):
        raise ValueError("Expected positive finite pixel size, diameter and spacing")
    p, r = _paths(pred, psize, spacing), _paths(refs, psize, spacing)
    radius = diameter*.25
    i, j = _candidates(p, r, radius*(1+_EPS))
    aligned = _angles(p.unit[i], r.unit[j]) <= 30.+_EPS
    cp, npred, _, joins = _lengths(p, r, i, j, aligned, radius)
    cr, nref, recovered, fragments = _lengths(r, p, j, i, aligned, radius)
    errors, angles = _segments(p, r, radius*(1+_EPS))
    return aggregate([dict(
        pred_traces=len(p.lengths), ref_traces=len(r.lengths),
        pred_length_A=float(p.lengths.sum()), ref_length_A=float(r.lengths.sum()),
        covered_pred_A=cp, covered_ref_A=cr, near_pred_A=npred, near_ref_A=nref,
        recovered_traces=recovered, fragmented_traces=fragments, false_joins=joins,
        pred_segments=len(p.centres), ref_segments=len(r.centres),
        errors_A=errors, angles_deg=angles)])
