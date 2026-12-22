# SPDX-License-Identifier: AGPL-3.0-only
"""Convert new ordered predictions into native-grid CryoSPARC segment metadata.

Each event contains one aligned exposure's binned-image predictions. XY values
are fractional native pixel indices. The audited tracer had a positive
position origin and an arc longer than its centre span. We count one nominal
step up to the first centre, then measured polyline distances to the last.
The resulting arc includes that step, the straight length joins the two
endpoint centres, and sinuosity is arc/chord. The exact native integration
rule is unknown. This convention applies only to new predictions.

NCC and Local Power store two whole-path measurements. The defaults are
confidence and filament/arc_length_A in Å. The raw model score remains in
the batch file even if both display axes use geometric measurements.
No particle UIDs are assigned here. The output job owns those IDs.
"""
from hashlib import sha256
import math
import os

import numpy as np

from filament_geometry import export_rows
from filament_metadata import FILAMENT_SCHEMA


# Only the particle CTF fields present in the audited v5.1 filament schema.
CTF_SCHEMA = {
    "ctf/type": (np.dtype(object), ()),
    "ctf/exp_group_id": (np.dtype("uint32"), ()),
    **{"ctf/"+k: (np.dtype("float32"), ()) for k in (
        "accel_kv", "cs_mm", "amp_contrast", "df1_A", "df2_A", "df_angle_rad",
        "phase_shift_rad", "scale", "scale_const", "bfactor")},
    **{"ctf/"+k: (np.dtype("float32"), (2,)) for k in ("shift_A", "tilt_A", "trefoil_A")},
    **{"ctf/"+k: (np.dtype("float32"), (4,)) for k in ("tetra_A", "anisomag")},
}
_TRACK = "filament/filament_uid"
AXIS_LABELS = {"confidence":"trace confidence (0–1)", "arc_length_A":"filament length (Å)",
               "curvature":"curvature (°/100 nm)", "wiggle":"wiggliness (°/100 nm)"}


def axis_config(options):
    """Validate a pair of distinct whole-trace measurements before starting a job."""
    ncc = options.get("filament_ncc", "confidence")
    power = options.get("filament_power", "arc_length_A")
    if (not isinstance(ncc,str) or not isinstance(power,str)
            or ncc not in AXIS_LABELS or power not in AXIS_LABELS or ncc==power):
        raise ValueError("Choose two different filament statistics for NCC and Local Power.")
    return dict(filament_ncc=ncc,filament_power=power)


def axis_values(fields, scores, axes):
    """Turn rates from smoothed centre tangents over the measured centre span.

    Use the shortest signed change between adjacent poses and never cross a
    trace boundary. Wiggliness counts only the turning in excess of a bend
    in one direction. Both metrics are invariant to tracing direction.
    """
    values = {"confidence":np.asarray(scores,np.float32),
              "arc_length_A":np.asarray(fields["filament/arc_length_A"],np.float32)}
    if {"curvature","wiggle"}.intersection(axes.values()):
        if not len(scores):
            return np.empty(0,np.float32),np.empty(0,np.float32)
        ids = np.asarray(fields[_TRACK],np.uint64)
        start = np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1]])
        end = np.r_[start[1:]-1,len(ids)-1]
        pos = np.asarray(fields["filament/position_A"],float)
        span = pos[end]-pos[start]
        if not (span>0).all():
            raise ValueError("A turn rate requires distinct ordered filament centres.")
        delta = np.diff(np.asarray(fields["filament/filament_pose"],float))
        turns = np.r_[np.arctan2(np.sin(delta),np.cos(delta)),0.]
        turns[end] = 0.
        left = np.add.reduceat(np.maximum(turns,0.),start)
        right = np.add.reduceat(np.maximum(-turns,0.),start)
        scale = np.degrees(1000./span)
        for name,amount in (("curvature",left+right),("wiggle",2*np.minimum(left,right))):
            if name in axes.values():
                rate = (amount*scale).astype(np.float32)
                if not np.isfinite(rate).all():
                    raise ValueError("Filament turn rate exceeds the score field precision.")
                values[name] = np.repeat(rate,end-start+1)
    return values[axes["filament_ncc"]],values[axes["filament_power"]]


# Traced particles in the native audit had these defaults, including both
# multiplicative scales. The remaining nine fields come from the exposure.
_CTF_DEFAULTS = {"ctf/scale":1, "ctf/scale_const":1, "ctf/bfactor":0,
                 "ctf/shift_A":0, "ctf/tilt_A":0, "ctf/trefoil_A":0,
                 "ctf/tetra_A":0, "ctf/anisomag":0}


def _uid(value):
    if (not isinstance(value, str) or len(value)>20 or not value.isascii() or not value.isdecimal()
            or str(int(value))!=value or int(value)>=2**64):
        raise ValueError("Expected a decimal uint64 identifier")
    return value


def _number(value):
    return (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
            and math.isfinite(value))


def empty_event(item, axes):
    """Preserve the native filament columns when there was no usable input."""
    event = dict(uid=_uid(item["uid"]), xy=[], scores=[], filament={k:[] for k in FILAMENT_SCHEMA})
    return _with_axes(event, axes)


def encode(item, traces, plane, *, factor, diameter, spacing, axes=None):
    """Create one JSON-safe event. Diameter and nominal segment spacing are in Å.

    Trace points are ordered segment centres in binned zero-based XY pixels.
    The native detector includes any incomplete right and bottom bins.
    """
    uid = _uid(item["uid"])
    native = np.asarray(item["native_shape"])
    pixel = item["native_psize_A"]
    if (not isinstance(factor,(int,np.integer)) or isinstance(factor,bool) or factor<1
            or native.shape!=(2,) or native.dtype.kind not in "iu" or (native<=0).any()
            or not all(_number(v) and v>0 for v in (pixel, diameter, spacing, item["psize_A"]))
            or not math.isclose(pixel*factor,item["psize_A"],rel_tol=1e-6)):
        raise ValueError("Inconsistent native sampling, diameter or spacing")
    shape = native//factor
    plane = np.asarray(plane)
    if (not np.array_equal(shape,item["shape"]) or not np.array_equal(shape,plane.shape)
            or not plane.size or plane.dtype!=np.float32 or not np.isfinite(plane).all()):
        raise ValueError("Expected a finite float32 plane on the declared binned grid")
    event = dict(uid=uid, xy=[], scores=[], filament={k:[] for k in FILAMENT_SCHEMA})
    names = set()
    for trace in traces:
        name, score = trace.get("id"), trace.get("score")
        if not isinstance(name,str) or not name or name in names:
            raise ValueError("Expected distinct nonempty trace identifiers")
        names.add(name)
        if not _number(score) or not 0<=score<=1:
            raise ValueError("Expected a path confidence in [0,1]")
        points = np.asarray(trace.get("points"))
        if (points.ndim!=2 or points.shape[1]!=2 or points.dtype.kind not in "fiu"
                or not np.all((points>=0) & (points<shape[::-1]))):
            raise ValueError("Invalid binned trace points")
        # Unbin pixel centres, then compute fractions against the full detector.
        native_xy = (points.astype(np.float64)+.5)*factor-.5
        digest = sha256(native_xy.astype("<f8",copy=False).tobytes()).hexdigest()[:16]
        rows = export_rows(dict(id=name+"-"+digest, points=native_xy), uid=uid, shape=native,
                           psize=pixel, spacing=spacing)
        for row in rows:
            event["xy"].append([row["location/center_x_frac"],row["location/center_y_frac"]])
            event["scores"].append(float(score))
            for key, values in event["filament"].items():
                values.append(row[key])
    return _with_axes(event, axes)


def _with_axes(event, axes):
    if axes is None:
        event["power"] = event["filament"]["filament/arc_length_A"].copy()
    else:
        config = axis_config(axes)
        ncc,power = axis_values(event["filament"],event["scores"],config)
        event.update(config, power=power.tolist())
        if config["filament_ncc"]!="confidence":
            event["ncc"] = ncc.tolist()
    return event


def _array(values, key, n, tail=()):
    a = np.asarray(values)
    if n==0 and a.shape==(0,):
        return np.empty((0,*tail), np.float32)
    if a.shape!=(n,*tail) or a.dtype.kind not in "fiu":
        raise ValueError(f"Invalid shape or type for {key}")
    with np.errstate(over="ignore"):
        a = a.astype(np.float32, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite values for {key}")
    return a


def event_columns(event, seen):
    fields = event.get("filament")
    if not isinstance(fields,dict) or fields.keys()!=FILAMENT_SCHEMA.keys():
        raise ValueError("Expected all ten filament columns")
    n = len(event["xy"])
    xy = _array(event["xy"],"xy",n,(2,))
    score = _array(event.get("scores"),"scores",n)
    power = _array(event.get("power"),"power",n)
    if ((xy<0).any() or (xy>=1).any() or (score<0).any() or (score>1).any() or (power<0).any()):
        raise ValueError("Invalid segment location, score or power")
    ids = fields[_TRACK]
    if not isinstance(ids,list) or len(ids)!=n:
        raise ValueError("Invalid filament UID count")
    track = np.asarray([int(_uid(k)) for k in ids],np.uint64)
    result = {_TRACK:track}
    for key, (_, tail) in FILAMENT_SCHEMA.items():
        if key!=_TRACK:
            result[key] = _array(fields[key],key,n,tail)
    axes = axis_config(event)
    ncc,expected = axis_values(result,score,axes)
    if "filament_power" in event and not np.array_equal(power,expected):
        raise ValueError("Local Power differs from the selected trace statistic.")
    # Unlabelled older private files used local variance. Derive their new
    # default axis from the validated track geometry.
    result["pick_stats/power"] = expected
    if axes["filament_ncc"]!="confidence":
        if not np.array_equal(_array(event.get("ncc"),"ncc",n),ncc):
            raise ValueError("NCC differs from the selected trace statistic.")
        result["pick_stats/ncc_score"] = ncc
    if not n:
        return result
    first = np.flatnonzero(np.r_[True, track[1:]!=track[:-1]])
    last = np.r_[first[1:]-1,n-1]
    for k in track[first]:
        if int(k) in seen:
            raise ValueError("A filament UID recurs on another track or exposure")
        seen.add(int(k))
    counts = last-first+1
    if (counts<2).any():
        raise ValueError("A track requires at least two centres")
    if not np.array_equal(score,np.repeat(score[first],counts)):
        raise ValueError("Confidence changed within a filament.")
    for suffix, indices in (("start_frac", first), ("end_frac", last)):
        if not np.array_equal(result["filament/"+suffix], np.repeat(xy[indices],counts,axis=0)):
            raise ValueError("Filament endpoints differ from the ordered locations")
    for suffix in ("arc_length_A","straight_length_A","sinuosity","inter_box_dist_A"):
        values = result["filament/"+suffix]
        if (values<=0).any() or not np.array_equal(values,np.repeat(values[first],counts)):
            raise ValueError(f"Inconsistent {suffix} along track")
    pos = result["filament/position_A"]
    arc = result["filament/arc_length_A"]
    if (np.any(pos[first]!=result["filament/inter_box_dist_A"][first]) or np.any(pos[last]!=arc[last])
            or np.any((np.diff(pos)<=0) & (track[1:]==track[:-1]))
            or np.any(result["filament/curvature"]<0)
            or np.any(np.abs(result["filament/filament_pose"])>np.float32(np.pi))
            or not np.allclose(result["filament/sinuosity"],arc/result["filament/straight_length_A"],rtol=1e-6)):
        raise ValueError("Invalid new-track position, length, curvature or pose")
    return result


def _particle_ctf(data, indices):
    fields = set(data.fields() if hasattr(data,"fields") else data.keys())
    missing = CTF_SCHEMA.keys()-_CTF_DEFAULTS.keys()-fields
    if missing:
        raise ValueError(f"Missing exposure CTF columns {sorted(missing)}")
    result = {}
    for key, (dtype, tail) in CTF_SCHEMA.items():
        if key in _CTF_DEFAULTS:
            result[key] = np.full((len(indices),*tail),_CTF_DEFAULTS[key],dtype)
            continue
        values = np.asarray(data[key])
        if values.shape!=(len(data["uid"]),*tail):
            raise ValueError(f"Invalid exposure shape for {key}")
        if key=="ctf/type":
            used, inverse = np.unique(indices,return_inverse=True)
            if not all(isinstance(v,(bytes,str)) and len(v)>0 for v in values[used]):
                raise ValueError("Invalid CTF type")
            result[key] = np.asarray([os.fsdecode(v) for v in values[used]],object)[inverse]
        elif key=="ctf/exp_group_id":
            selected = values[indices]
            if selected.dtype.kind not in "iu" or (selected<0).any() or (selected>2**32-1).any():
                raise ValueError("Invalid exposure group identifier")
            result[key] = selected.astype(dtype,copy=False)
        else:
            result[key] = _array(values[indices],key,len(indices),tail)
    return result


def columns(events, src):
    """Return typed filament, Local Power, auxiliary stats and particle CTF in event order.

    src is a reloaded aligned exposure source with .rows keyed by decimal UID.
    The bridge supplies location, NCC and allocated particle IDs separately.
    Defocus is the exposure-level pair here. A local spline correction, if
    available, must be applied by the caller at these segment coordinates.
    """
    seen, tracks = set(), set()
    parts, rows, counts = {}, [], []
    uids = np.asarray(src.data["uid"])
    if uids.ndim!=1 or uids.dtype.kind not in "ui" or len(np.unique(uids))!=len(uids):
        raise ValueError("Invalid or duplicated exposure UIDs")
    axes = None
    for event in events:
        current = axis_config(event)
        if axes is not None and current!=axes:
            raise ValueError("Filament score mapping changed within a run.")
        axes = current
        uid = _uid(event["uid"])
        i = src.rows.get(uid)
        if (i is None or uid in seen or not 0<=i<len(uids) or int(uids[i])!=int(uid)):
            raise ValueError("Missing, stale or repeated exposure UID")
        seen.add(uid)
        group = event_columns(event,tracks)
        rows.append(i)
        counts.append(len(group[_TRACK]))
        for key, values in group.items():
            parts.setdefault(key,[]).append(values)
    if not parts:
        raise ValueError("Missing filament events")
    indices = np.repeat(np.asarray(rows,dtype=np.intp),counts)
    return complete_columns(parts, src.data, indices)


def complete_columns(parts, data, indices):
    """Combine validated track columns and attach each segment's exposure metadata."""
    result = {key:np.concatenate(blocks) for key,blocks in parts.items()}
    result["pick_stats/template_idx"] = np.zeros(len(indices),np.uint32)
    result["pick_stats/angle_rad"] = np.zeros(len(indices),np.float32)
    result.update(_particle_ctf(data,indices))
    return result
