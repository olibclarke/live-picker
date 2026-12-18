# SPDX-License-Identifier: AGPL-3.0-only
"""Read particle metadata for review, restricted to the editable micrographs."""
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

import cs_bridge as cs


def _training(sample):
    # Look up by the original exposure UID, never the position in a job output.
    fields = {int(cs.uid(sample.rows[i]["uid"])): i for i in sample.training_fields}
    if not fields or len(fields) != len(sample.training_fields):
        raise ValueError("Expected distinct training micrographs")
    return fields


def _centre(row, factor, fx, fy):
    """Map native pixel centres to Teach corner coordinates."""
    if not (0 <= fx < 1 and 0 <= fy < 1):
        return None
    height, width = row["native_shape"]
    x, y = (fx*width + .5) / factor, (fy*height + .5) / factor
    h, w = row["shape"]
    if x < w and y < h:
        return x, y
    # Binning discards incomplete rows and columns. Never clip picks to the edge.
    return None


def saved_picks(sample):
    """Review previously exported references. Any refinement was applied at export."""
    manifest = sample.manifest
    endpoint = manifest.get("sources", {}).get("references")
    if not endpoint:
        raise ValueError("This sample has no saved reference job")
    total = sum(len(row["refs"]) for row in manifest["images"])
    outside, picks = total, []
    for uid, i in _training(sample).items():
        row = sample.rows[i]
        outside -= len(row["refs"])
        particle_ids = row.get("ref_uids")
        if particle_ids is not None and len(particle_ids)!=len(row["refs"]):
            raise ValueError("Saved particle identities do not match the reference positions")
        for j, (fx, fy) in enumerate(row["refs"]):
            centre = _centre(row, manifest["bin"], fx, fy)
            if centre is not None:
                x, y = centre
                # Older exports contain only the location fractions.
                key = cs.uid(particle_ids[j]) if particle_ids is not None else f"saved:{uid}:{j}"
                picks.append(dict(field=i, x=x, y=y, uid=key))
    return dict(project=manifest["project"], endpoint=endpoint,
                alignment="3D" if manifest.get("refined_centres") else "stored",
                total=total, outside=outside, off_grid=total-outside-len(picks), picks=picks)


def _candidates(sample, data, endpoint, alignment):
    fields = _training(sample)
    factor = sample.manifest["bin"]
    mode = None if alignment=="stored" else alignment
    d = cs.reference_columns(SimpleNamespace(data=data,endpoint=endpoint), mode)
    particle = np.asarray(d["uid"])
    total = len(particle)
    if not total or particle.ndim!=1 or particle.dtype.kind not in "iu" or (particle<0).any():
        raise ValueError(f"Invalid or empty particle UIDs in {endpoint}")
    if np.unique(particle).size != total:
        raise ValueError(f"Duplicate particle UIDs in {endpoint}")
    mics = d["location/micrograph_uid"]
    matched = np.flatnonzero(np.isin(mics, np.array(list(fields), dtype=np.uint64)))
    picks = []
    for j in matched:
        i = fields[int(mics[j])]
        row = sample.rows[i]
        frac = cs.reference_fraction(d, j, row, mode, skip_off_grid=True)
        if frac is None:
            continue
        centre = _centre(row, factor, *frac)
        if centre is not None:
            x, y = centre
            picks.append(dict(field=i, x=x, y=y, uid=str(int(particle[j]))))
    return dict(project=sample.manifest["project"], endpoint=endpoint, alignment=alignment,
                total=total, outside=total-len(matched), off_grid=len(matched)-len(picks), picks=picks)


def read_picks(sample, endpoint, alignment, instance_info=None):
    """Resolve a completed job in the sample project. Ambiguity returns choices only."""
    if not isinstance(endpoint, str) or not re.fullmatch(r"[Jj][1-9]\d*(?::[A-Za-z0-9_.-]+)?", endpoint):
        raise ValueError("Enter a particle job such as J12 or J12:particles")
    if alignment not in ("stored", "2D", "3D"):
        raise ValueError("Choose stored centres, 2D shifts or 3D shifts")
    project = cs.ident(sample.manifest["project"], "P")
    job_id, _, group = endpoint.partition(":")
    job_id = job_id.upper()
    options = SimpleNamespace(project=project, instance_info=instance_info or Path.home()/"instance_info.json")
    try:
        job = cs.connect(options).find_job(job_id)
        status, outputs = job.status, job.outputs
    except Exception:
        raise ValueError(f"Could not open {project}/{job_id}. Check the job and CryoSPARC connection.") from None
    if status != "completed":
        raise ValueError(f"Choose a completed particle job. {job_id} is not complete.")
    slots = ["location"] if alignment == "stored" else ["location", "alignments"+alignment]
    compatible = [key for key, spec in outputs.items()
                  if spec.type == "particle" and spec.num_items != 0
                  and set(slots) <= {s.name for s in (*spec.slots, *spec.results)}]
    choices = [f"{job_id}:{name}" for name in compatible]
    if not group and len(compatible) > 1:
        return dict(project=project, choices=choices)
    if not group and len(compatible) == 1:
        group = compatible[0]
    if group not in compatible:
        if choices:
            raise ValueError("Choose a compatible particle output from " + ", ".join(choices))
        raise ValueError(f"{job_id} has no populated particle output with " + " and ".join(slots))
    selected = f"{job_id}:{group}"
    try:
        data = job.load_output(group, slots=slots)
    except Exception:
        raise ValueError(f"Could not read {selected}. Check the output and CryoSPARC access.") from None
    return _candidates(sample, data, selected, alignment)
