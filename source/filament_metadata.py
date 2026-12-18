# SPDX-License-Identifier: AGPL-3.0-only
"""Offline passthrough of the existing CryoSPARC filament slot.

Rows are existing segments. All ten columns travel together, including XY
endpoints and original track distances. No pose or geometry is calculated.
"""
import numpy as np


FILAMENT_SCHEMA = {
    "filament/filament_uid": (np.dtype(np.uint64), ()),
    "filament/start_frac": (np.dtype(np.float32), (2,)),
    "filament/end_frac": (np.dtype(np.float32), (2,)),
    **{"filament/"+name: (np.dtype(np.float32), ()) for name in (
        "arc_length_A", "straight_length_A", "filament_pose", "inter_box_dist_A",
        "position_A", "curvature", "sinuosity",
    )},
}


def _slot(dataset, *, bind=False):
    if hasattr(dataset, "fields"):
        fields = set(dataset.fields())
    elif isinstance(dataset, np.ndarray):
        fields = set(dataset.dtype.names or ())
    else:
        fields = set(dataset.keys())
    actual = {k for k in fields if k.startswith("filament/")}
    if actual != FILAMENT_SCHEMA.keys():
        missing = sorted(FILAMENT_SCHEMA.keys() - actual)
        extra = sorted(actual - FILAMENT_SCHEMA.keys())
        raise ValueError(f"Unexpected filament schema. Missing {missing}, extra {extra}")
    columns = {k: np.asarray(dataset[k]) for k in FILAMENT_SCHEMA}
    n = columns["filament/filament_uid"].size
    for key, (dtype, trailing) in FILAMENT_SCHEMA.items():
        a = columns[key]
        if a.dtype != dtype or a.shape != (n, *trailing):
            raise ValueError(f"{key} requires {dtype} with shape {(n, *trailing)}, got {a.dtype} {a.shape}")
    ids = np.asarray(dataset["uid"]) if "uid" in fields else None
    if bind or ids is not None:
        if ids is None or ids.dtype != np.uint64 or ids.shape != (n,):
            raise ValueError(f"Particle uid requires uint64 with shape {(n,)}")
    return columns, ids, n


def _indices(indices, n):
    if indices is None:
        return None
    if isinstance(indices, (list, tuple)):
        if not indices:
            return np.empty(0, dtype=np.intp)
        if any(isinstance(i, (bool, np.bool_)) for i in indices):
            raise ValueError("Use integer row indices instead of a boolean mask")
    a = np.asarray(indices)
    if (a.ndim != 1 or a.dtype.kind not in "iu" or np.any(a < 0) or np.any(a >= n)
            or np.unique(a).size != len(a)):
        raise ValueError("Expected distinct in-range integer row indices")
    return a.astype(np.intp, copy=False)


def filament_columns(dataset, indices=None):
    """Return detached arrays keyed by full filament field name, in selected order.

    Accept a CryoSPARC Dataset, structured NumPy array or mapping of arrays.
    Only the filament slot is returned. Use integer row indices for a subset
    or permutation.
    """
    columns, _, n = _slot(dataset)
    take = _indices(indices, n)
    return {k: a.copy() if take is None else a[take] for k, a in columns.items()}


def _aligned(source, output, indices):
    columns, source_ids, n = _slot(source, bind=True)
    destination, output_ids, _ = _slot(output, bind=True)
    take = _indices(indices, n)
    selected = source_ids if take is None else source_ids[take]
    if len(output_ids) != len(selected):
        raise ValueError("Output row count differs from the selected source rows")
    src, dst = selected.argsort(), output_ids.argsort()
    ordered = selected[src]
    if np.any(ordered[:-1] == ordered[1:]):
        raise ValueError("Selected particle uid values must be unique")
    if not np.array_equal(ordered, output_ids[dst]):
        raise ValueError("Output particle uid values differ from the selected source rows")
    rows = np.empty_like(src)
    rows[dst] = src if take is None else take[src]
    return {k: a[rows] for k, a in columns.items()}, destination


def _compare(expected, actual):
    for key, wanted in expected.items():
        # Compare native bits, preserving signed zeros and any NaN payloads.
        bits = np.uint32 if wanted.dtype == np.float32 else np.uint64
        if not np.array_equal(wanted.view(bits), actual[key].view(bits)):
            raise ValueError(f"Filament values differ for {key}")


def verify_filament_columns(source, output, indices=None):
    """Verify an output against the selected source by particle uid, read-only."""
    expected, actual = _aligned(source, output, indices)
    _compare(expected, actual)


def write_filament_columns(source, output, indices=None):
    """Fill and check an existing allocation with the selected particle UIDs.

    Output row order may differ. Both sides must contain the same unique
    particle IDs after source selection. Particle IDs and other slots stay intact.
    This function only writes in memory. It never saves or publishes a job.
    """
    expected, destination = _aligned(source, output, indices)
    for key, a in destination.items():
        if not a.flags.writeable:
            raise ValueError(f"Output column is read-only for {key}")
    for key, a in destination.items():
        np.copyto(a, expected[key], casting="no")
    actual, _, _ = _slot(output, bind=True)
    _compare(expected, actual)
