# SPDX-License-Identifier: AGPL-3.0-only
"""Read curated CryoSPARC particle centres and stream only their micrographs."""
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import cs_bridge as cs
from teach_import import _centre


def _sources(options, alignment):
    """Resolve groups before opening any image files. Respect the active user's login."""
    config = SimpleNamespace(project=cs.ident(options["project"], "P"),
                             instance_info=options.get("instance_info") or Path.home()/"instance_info.json",
                             masks=options.get("masks"), auto_masks=options.get("auto_masks", False))
    project = cs.connect(config)

    def source(field, slots, optional=(), **kwargs):
        kind = "particle" if field == "references" else "exposure"
        src = cs.source(project, options[field], kind, slots, optional, field=field, **kwargs)
        if getattr(src.job, "status", "completed") != "completed":
            raise ValueError(f"Choose a completed job. {src.endpoint} is {src.job.status}.")
        return src

    automatic = config.auto_masks and not config.masks
    native = getattr(config, "native_masks_available", True)
    auto_den = options.get("auto_denoised") and not options.get("denoised")
    raw = source("job", [cs.RAW], [cs.DENOISED] if auto_den else [], auto_masks=automatic and native)
    refs = source("references", ["location"] + (["alignments"+alignment] if alignment else []))
    extras = {}
    if options.get("denoised"):
        extras["denoised"] = source("denoised", [cs.RAW, cs.DENOISED])
    elif auto_den and cs.DENOISED+"/path" in cs.columns(raw.data):
        extras["denoised"] = raw
    if "denoised" in extras and not cs.validate_denoised_mapping(
            project, raw, extras["denoised"], automatic=auto_den):
        del extras["denoised"]
    if config.masks:
        extras["mask"] = source("masks", [cs.RAW, "annotation_blob"], ["junk_mask_params"])
    elif automatic and not native:
        raw.mask_warning = "Native junk masks require CryoSPARC 5.1 or newer."
    elif automatic and not raw.mask_warning and "annotation_blob/is_annotated" in cs.columns(raw.data):
        extras["mask"] = raw
    return project, raw, refs, extras


def _read(project, plans, mask, automatic, summary, on_skip):
    """The same working pixels and eroded interiors used by interactive Teach."""
    factor = summary["bin"]
    for item, denoised, xy in plans:
        try:
            image = cs.load_plane(project, denoised or item, item, factor, None, denoised is not None)
        except cs.UnusableImage:
            summary["skipped_fields"] += 1
            summary["skipped_positives"] += len(xy)
            if len(summary["skipped_indices"]) < 8:
                summary["skipped_indices"].append(item["source_index"])
            if on_skip:
                on_skip(summary)
            continue
        junk = None
        if mask is not None:
            try:
                junk = cs.mask_interior(project, mask, mask.rows[item["uid"]], factor, None, auto=True)
                if junk is not None and not junk.any():
                    junk = None
            except Exception:
                if not automatic:
                    raise
                summary["mask_failures"] += 1
        yield image, xy.tolist(), junk
    if summary["skipped_fields"] == summary["fields"]:
        raise ValueError("All pretraining micrographs were unusable. Check the source images or choose another job.")


def prepare(options, *, on_skip=None):
    """Plan from metadata, returning JSON counts plus an iterator of (image, centres, mask).

    The review image limit and offset apply only to the later interactive
    sample. Exclude every UID in that sample, including its read-only test set.
    """
    if options.get("mode", "particle") != "particle" or not options.get("references"):
        raise ValueError("Choose a curated particle job to pretrain YOLO.")
    alignment = options.get("alignment", "stored")
    if alignment not in ("stored", "2D", "3D"):
        raise ValueError("Choose stored centres, 2D shifts or 3D shifts.")
    shift = None if alignment == "stored" else alignment
    reserved = options.get("exclude_uids", ())
    if not isinstance(reserved, (list, tuple, set, frozenset)):
        raise ValueError("Expected a list of review micrograph UIDs.")
    exclude = {cs.uid(uid) for uid in reserved}
    diameter = cs.positive(options["diameter"], "particle diameter")
    factor = options.get("bin")
    if factor is not None and (type(factor) is not int or factor < 1):
        raise ValueError("Binning must be a positive integer.")
    project, raw, refs, extras = _sources(options, shift)
    columns = cs.reference_columns(refs, shift)
    ids = columns["location/micrograph_uid"]
    # Preserve all 64 bits. One stable sort groups labels without a particle
    # table scan per exposure. Only compact coordinate arrays survive planning.
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    keys = np.fromiter(map(int, raw.rows), dtype=np.uint64, count=len(raw.rows))
    lo = sorted_ids.searchsorted(keys)
    hi = sorted_ids.searchsorted(keys, side="right")
    outside = len(ids) - int((hi-lo).sum())
    excluded = off_grid = positives = 0
    plans = []
    assignment = sha256()
    pixel = None
    den = extras.get("denoised")
    mask = extras.get("mask")
    for k in np.flatnonzero(hi > lo):
        uid = str(int(keys[k]))
        indices = order[lo[k]:hi[k]]
        if uid in exclude:
            excluded += len(indices)
            continue
        item = cs._exposure_info(raw, extras, uid, raw.rows[uid])
        item["source_index"] = raw.rows[uid]
        psize, shape = item["native_psize_A"], item["native_shape"]
        if pixel is None:
            pixel = psize
            factor = factor or cs.review_bin(diameter/pixel, shape, 1, False)
        if not math.isclose(psize, pixel, rel_tol=1e-6):
            raise ValueError("Choose pretraining micrographs with a common pixel size.")
        if diameter/psize < 8*factor or diameter/psize >= min(shape)/2:
            raise ValueError("Check particle diameter and binning for the pretraining micrographs.")
        item["shape"] = [n//factor for n in shape]
        points = []
        for j in indices:
            frac = cs.reference_fraction(columns, j, item, shift, skip_off_grid=True)
            xy = _centre(item, factor, *frac) if frac is not None else None
            if xy is None:
                off_grid += 1
            else:
                points.append(xy)
        if not points:
            continue
        denoised = None
        if den is not None:
            denoised = cs.geometry(den.data, den.rows[uid], cs.DENOISED)
            cs.check_extent(item, denoised)
        # Detect a changed source or shifted coordinates even if the number
        # of particles in the checked plan remains the same.
        xy = np.asarray(points, dtype="<f8")
        assignment.update(json.dumps([item, denoised, len(xy)], sort_keys=True).encode())
        assignment.update(xy)
        plans.append((item, denoised, xy))
        positives += len(points)
    if not plans:
        raise ValueError(f"No usable picks from {refs.endpoint} on {raw.endpoint} outside the review sample. "
                         f"{excluded:,} reserved for review, {outside:,} unmatched, {off_grid:,} off grid. "
                         "Check the sources or reserve fewer images.")
    # Mix acquisition order so late updates do not all come from the same grid area.
    np.random.default_rng(1729).shuffle(plans)
    summary = dict(project=cs.ident(options["project"], "P"), job=raw.endpoint, references=refs.endpoint,
                   alignment=alignment, assignment=assignment.hexdigest(),
                   total=len(ids), outside=outside, excluded=excluded, off_grid=off_grid,
                   positives=positives, fields=len(plans), skipped_fields=0, skipped_positives=0, skipped_indices=[],
                   bin=factor, diameter_px=diameter/(pixel*factor),
                   input_kind="denoised" if den else "raw", denoised=den.endpoint if den else None,
                   masks=mask.endpoint if mask else None, mask_failures=0,
                   mask_warnings=[raw.mask_warning] if raw.mask_warning else [])
    return summary, _read(project, plans, mask, not options.get("masks"), summary, on_skip)
