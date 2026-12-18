# SPDX-License-Identifier: AGPL-3.0-only
"""Read-only, offline adapter for native CryoSPARC 5.1+ junk annotations.

Example using already loaded exposure datasets from the same project:

    exposures = image_job.load_output(image_group)
    masks = junk_detector_job.load_output(mask_group)
    weak = weak_negative_mask(project_dir, exposures, masks, exposure_uid,
                              positives_xy=keep_xy + overlap_xy,
                              exclusion_radius_A=particle_diameter_A / 2)

For an older native output without junk_mask_params, explicitly select
labels_if_unconfigured=("carbon_gold",) to use just the support interior.
The default guard in that case is 50 Å plus one annotation cell.

Requires NumPy and SciPy, plus read access to the project label files. The
datasets can also be mappings of field names to columns. No API calls, writes,
or credentials are needed here. Use only for the matching real micrograph.
"""
import operator
import os
from pathlib import Path
import re

import numpy as np


def _row(dataset, uid):
    ids = np.asarray(dataset["uid"])
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or np.any(ids < 0):
        raise ValueError("Exposure UIDs must be nonnegative integers")
    rows = np.flatnonzero(ids.astype(np.uint64, copy=False) == np.uint64(operator.index(uid)))
    if rows.size != 1:
        raise ValueError(f"Expected one row for exposure {uid}, got {rows.size}")
    return int(rows[0])


def _geometry(dataset, row):
    shape = tuple(map(operator.index, dataset["micrograph_blob/shape"][row]))
    pixel = float(dataset["micrograph_blob/psize_A"][row])
    if len(shape) != 2 or min(shape) <= 0 or not np.isfinite(pixel) or pixel <= 0:
        raise ValueError("Invalid micrograph geometry")
    return shape, pixel


def _interior(project_dir, masks, row, shape, pixel, labels_if_unconfigured, extra_margin_A):
    from scipy.ndimage import minimum_filter

    fields = set(masks.fields() if hasattr(masks, "fields") else masks.keys())

    def read(key):
        if key not in fields:
            raise ValueError(f"Missing native mask setting {key}")
        return masks[key][row]

    def annotation(name):
        return read("annotation_blob/" + name)

    def setting(name):
        return read("junk_mask_params/" + name)

    def normalize(name):
        key = re.sub("[^a-z0-9]", "", name.lower())
        return "carbongold" if key == "goldcarbon" else key

    if not annotation("is_annotated"):
        return None
    names = [normalize(v) for v in os.fsdecode(annotation("label_names")).split(",")]
    n = operator.index(annotation("num_labels"))
    if n <= 0 or n != len(names) or len(set(names)) != n:
        raise ValueError("Inconsistent junk label names")
    count = setting("num_labels") if "junk_mask_params/num_labels" in fields else None
    has_flags = "junk_mask_params/label_is_junk" in fields
    if count == 0 or (count is None and not has_flags):
        if not labels_if_unconfigured or isinstance(labels_if_unconfigured, str):
            raise ValueError("No junk selection configured. Specify labels_if_unconfigured.")
        requested = {normalize(v) for v in labels_if_unconfigured}
        if not requested or not requested.issubset(names):
            raise ValueError("Requested junk label absent from this annotation")
        active = np.array([name in requested for name in names])
        dilation, soft = 0.0, float(extra_margin_A)
    else:
        flags = np.asarray(setting("label_is_junk"))
        if (count != n or flags.ndim != 1 or len(flags) < n
                or not np.isin(flags, [0, 1]).all()):
            raise ValueError("Inconsistent junk label selection")
        active = flags[:n].astype(bool)
        dilation = float(setting("dilation_radius_A"))
        soft = float(setting("soft_pad_width_A"))
    # Never turn a custom particle exclusion mask or background into negatives.
    native = {"carbongold", "intrinsicice", "extrinsicice"}
    if any(name not in native for name, enabled in zip(names, active) if enabled):
        raise ValueError("Only native carbon/gold and ice labels can supply weak negatives")

    full = os.fsdecode(annotation("path")) if "annotation_blob/path" in fields else ""
    suffix = "" if full else "_small"
    path = full or os.fsdecode(annotation("path_small"))
    grid_pixel = float(annotation("psize_A" + suffix))
    if not path or not np.isfinite(grid_pixel) or grid_pixel <= 0:
        raise ValueError("Missing mask path or invalid sampling")
    labels = np.load(Path(project_dir) / path.removeprefix(">"), mmap_mode="r", allow_pickle=False)
    if not isinstance(labels, np.ndarray):
        labels.close()
        raise ValueError("Expected a single native .npy annotation array")
    idx = operator.index(annotation("idx"))
    if labels.ndim == 3 and 0 <= idx < len(labels):
        labels = labels[idx]
    elif labels.ndim != 2 or idx != 0:
        raise ValueError("Invalid annotation stack index")
    if (labels.shape != tuple(annotation("shape" + suffix)) or not labels.size
            or labels.dtype.kind not in "bui" or labels.min() < 0 or labels.max() >= n):
        raise ValueError("Invalid annotation grid or label IDs")
    # Allow one coarse pixel of rounding when the detector size is not divisible.
    if np.any(abs(np.array(labels.shape) * grid_pixel - np.array(shape) * pixel)
              > max(grid_pixel, pixel) * 1.001):
        raise ValueError("Annotation field of view differs from the micrograph")

    if not np.isfinite([dilation, soft]).all() or soft < 0:
        raise ValueError("Invalid junk mask edge settings")
    # Training is deliberately conservative. Exclude one label cell plus
    # both edge widths on the original grid, regardless of dilation sign.
    margin = 1 + int(np.ceil((abs(dilation) + soft) / grid_pixel))
    if min(labels.shape) <= 2 * margin:
        return None
    selected = active[labels.astype(np.uint8) if labels.dtype.kind == "b" else labels]
    return minimum_filter(selected, size=2 * margin + 1, mode="constant", cval=0)


def _project_tiles(core, shape, stride):
    """Nearest label centre, pooled one axis at a time to avoid a detector-sized copy."""
    if core is None:
        return np.zeros(tuple(size // stride for size in shape), dtype=bool)
    for axis in (1, 0):
        size = shape[axis]
        pixels = np.arange(size // stride * stride) + 0.5
        indices = (pixels * core.shape[axis] / size).astype(np.intp)
        core = np.take(core, indices.reshape(-1, stride), axis=axis).all(axis=axis + 1)
    return core


def weak_negative_mask(project_dir, exposures, masks, uid, *, positives_xy,
                       exclusion_radius_A, stride=8, labels_if_unconfigured=None,
                       extra_margin_A=50.0):
    """Return bool [H//stride, W//stride] for weak centre loss only.

    Supply all positive centres in original zero-based (x, y) image pixels.
    True requires a whole stride tile inside confident junk, away from positive
    marks. False supplies no label. Regenerate when marks or settings change.
    Explicit label names and extra_margin_A apply only to unconfigured rows.
    A configured selection always wins, including an all-disabled selection.
    """
    shape, pixel = _geometry(exposures, _row(exposures, uid))
    row = _row(masks, uid)
    fields = set(masks.fields() if hasattr(masks, "fields") else masks.keys())
    if {"micrograph_blob/shape", "micrograph_blob/psize_A"} & fields:
        source_shape, source_pixel = _geometry(masks, row)
        if source_shape != shape or not np.isclose(source_pixel, pixel, rtol=1e-5, atol=0):
            raise ValueError("Mask and exposure micrograph geometry disagree")
    stride = operator.index(stride)
    if stride < 1 or stride > min(shape):
        raise ValueError("Invalid training stride")
    radius = float(exclusion_radius_A) / pixel
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Specify a positive particle exclusion radius in angstroms")
    core = _interior(project_dir, masks, row, shape, pixel, labels_if_unconfigured, extra_margin_A)
    tiles = _project_tiles(core, shape, stride)
    h, w = shape
    for x, y in positives_xy:
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Positive centre outside the exposure")
        # Include every pixel touched by the protection box, even for subpixel marks.
        x0, y0 = max(0, int(x - radius)) // stride, max(0, int(y - radius)) // stride
        x1, y1 = int(np.ceil(x + radius)) // stride, int(np.ceil(y + radius)) // stride
        tiles[y0:y1 + 1, x0:x1 + 1] = False
    return tiles
