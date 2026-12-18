# SPDX-License-Identifier: AGPL-3.0-only
"""Derive JSON segment metadata for newly traced, ordered filament centres.

Fractions invert the input loader's centre_frac * (width,height) convention.
Distances use the sampled polyline. segment_rows starts positions at zero.
Exported rows add one nominal step to the positions and arc length. Native position origins,
endpoint extrapolation and smoothing are unknown. The curvature estimate is
the unsigned difference in adjacent unwrapped edge directions divided by
their midpoint separation in Å. No native curve fitting is reproduced.

For retained native segments use filament_metadata.filament_columns instead.
This module only prepares in-memory rows. It performs no CryoSPARC writes.
"""
from hashlib import blake2b
import json
import math

import numpy as np

from filament_metadata import FILAMENT_SCHEMA, filament_columns


def _uid(micrograph, trace, index=None):
    # JSON distinguishes a trace (null index) from its indexed particle rows.
    key = json.dumps([micrograph, trace, index], separators=(',', ':')).encode('ascii')
    return int.from_bytes(blake2b(key, digest_size=8, person=b'live-filament-v1').digest(), 'big')


def _directions(edges, steps):
    """Interpolate edge angles to the centres and extrapolate at the two ends."""
    angles = np.unwrap(np.arctan2(edges[:, 1], edges[:, 0]))
    if len(angles) == 1:
        return np.repeat(angles, 2), np.zeros(2)
    rate = np.diff(angles) / ((steps[1:] + steps[:-1]) * .5)
    pose = np.r_[angles[0] - rate[0]*steps[0]*.5,
                 angles[:-1] + rate*steps[:-1]*.5,
                 angles[-1] + rate[-1]*steps[-1]*.5]
    return np.arctan2(np.sin(pose), np.cos(pose)), np.abs(np.r_[rate[0], rate, rate[-1]])


def arc_length_A(points, psize, spacing):
    """CryoSPARC arc length in Å with the same two float32 roundings as publication."""
    delta = np.diff(np.asarray(points, dtype=np.float64), axis=0)
    span = np.cumsum(np.hypot(*delta.T)*psize)[-1]
    return float(np.float32(span) + np.float32(spacing))


def export_rows(trace, *, uid, shape, psize, spacing):
    """Use the same position origin and whole-track length as the review filter."""
    rows = segment_rows(trace,uid=uid,shape=shape,psize=psize,spacing=spacing)
    offset = rows[0]['filament/inter_box_dist_A']
    length = float(np.float32(rows[0]['filament/arc_length_A']+offset))
    sinuosity = float(np.float32(length/rows[0]['filament/straight_length_A']))
    if not math.isfinite(length) or not math.isfinite(sinuosity):
        raise ValueError("Unrepresentable filament geometry")
    for row in rows:
        row['filament/position_A'] = float(np.float32(row['filament/position_A']+offset))
        row['filament/arc_length_A'] = length
        row['filament/sinuosity'] = sinuosity
    return rows


def segment_rows(trace, *, uid: str, shape, psize, spacing):
    """Return one row per supplied segment centre, in the original trace order.

    shape is (height, width) in binned pixels. psize is Å per binned pixel,
    spacing is nominal inter-box distance in Å. This function assumes points
    have already been resampled. Each trace must have a stable id unique on its
    micrograph. Generated identifiers remain stable for the same trace and
    segment index. All uint64 columns are decimal strings for browser use.
    """
    if (not isinstance(uid, str) or not uid.isascii() or not uid.isdecimal()
            or len(uid) > 20 or int(uid) >= 2**64 or str(int(uid)) != uid):
        raise ValueError('Expected a decimal uint64 micrograph uid')
    name = trace.get('id')
    if not isinstance(name, str) or not name:
        raise ValueError('Expected a stable nonempty trace id')
    extent = np.asarray(shape)
    if extent.shape != (2,) or extent.dtype.kind not in 'ui' or np.any(extent <= 0):
        raise ValueError('Expected positive integer height and width')
    if not all(math.isfinite(x) and x > 0 for x in (psize, spacing)):
        raise ValueError('Expected positive finite pixel size and spacing')
    points = np.asarray(trace['points'], dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
            or not np.isfinite(points).all() or np.any(points < 0) or np.any(points >= extent[::-1])):
        raise ValueError('Expected at least two finite xy centres within the micrograph')
    n = len(points)
    fractions = (points/extent[::-1]).astype(np.float32)
    edges = np.diff(points, axis=0)
    steps = np.hypot(*edges.T)*psize
    positions = np.r_[0., np.cumsum(steps)]
    chord = np.hypot(*(points[-1]-points[0]))*psize
    if not chord or np.any(steps <= 0):
        raise ValueError('Expected an open trace with distinct successive centres')
    poses, curvature = _directions(edges, steps)
    filament = _uid(uid, name)
    particles = [_uid(uid, name, i) for i in range(n)]
    if len(set(particles + [filament, int(uid)])) != n+2:
        raise ValueError('Filament or segment uid collision')
    values = {
        'filament/filament_uid': np.full(n, filament, dtype=np.uint64),
        'filament/start_frac': np.broadcast_to(fractions[0], (n, 2)),
        'filament/end_frac': np.broadcast_to(fractions[-1], (n, 2)),
        'filament/filament_pose': poses,
        'filament/inter_box_dist_A': np.full(n, spacing),
        'filament/position_A': positions,
        'filament/arc_length_A': np.full(n, positions[-1]),
        'filament/straight_length_A': np.full(n, chord),
        'filament/curvature': curvature,
        'filament/sinuosity': np.full(n, positions[-1]/chord),
    }
    with np.errstate(over='ignore', invalid='ignore'):
        columns = {key: value.astype(FILAMENT_SCHEMA[key][0], copy=False) for key, value in values.items()}
    columns['uid'] = np.asarray(particles, dtype=np.uint64)
    columns = filament_columns(columns)
    if (not all(np.isfinite(v).all() for v in columns.values())
            or np.any(np.diff(columns['filament/position_A']) <= 0) or np.any(fractions >= 1)):
        raise ValueError('Geometry exceeds the precision of the filament schema')
    result = []
    for i, (x, y) in enumerate(fractions.tolist()):
        row = {key: value[i].tolist() for key, value in columns.items()}
        row['filament/filament_uid'] = str(filament)
        row.update({'uid': str(particles[i]), 'location/micrograph_uid': uid,
                    'location/center_x_frac': x, 'location/center_y_frac': y})
        result.append(row)
    return result
