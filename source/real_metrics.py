# SPDX-License-Identifier: AGPL-3.0-only
"""Agreement with an incomplete reference picker, in original image pixels.

Recall means the fraction of reference centres recovered. Precision means the
fraction of predictions with a reference match. Unmatched predictions may be
real particles, and matched centres may share errors with the reference.
"""
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree


def _summary(predictions, references, errors):
    matched = len(errors)
    return {
        "predictions": predictions,
        "references": references,
        "matched": matched,
        "recall": matched / references if references else None,
        "precision": matched / predictions if predictions else None,
        "median_error_px": float(np.median(errors)) if errors else None,
        "p95_error_px": float(np.percentile(errors, 95)) if errors else None,
    }


def _coordinates(points):
    xy = np.asarray([(p["x"], p["y"]) for p in points], dtype=float).reshape(-1, 2)
    if not np.isfinite(xy).all():
        raise ValueError("Expected finite pixel coordinates")
    return xy


def _assign(a, b, radius):
    """Maximize pair count, then minimize total Euclidean distance."""
    n, m = len(a), len(b)
    neighbours = cKDTree(a).sparse_distance_matrix(cKDTree(b), radius, output_type="coo_matrix")
    # Each row may choose its own dummy column. The cost of one extra dummy
    # exceeds the largest possible total real distance after normalization.
    # Add the same positive constant to each edge so exact matches survive
    # scipy's removal of explicit zero-weight edges.
    rows = np.arange(n)
    cost = np.r_[neighbours.data / max(radius, 1.0), np.full(n, n + 1.0)] + 1.0
    graph = csr_matrix((cost, (np.r_[neighbours.row, rows], np.r_[neighbours.col, m + rows])),
                       shape=(n, m + n))
    i, j = min_weight_full_bipartite_matching(graph)
    return i[j < m], j[j < m]


def match(points, refs, radius):
    """Match one field within an inclusive radius, independently of scores.

    Pairs are [prediction index, reference index, separation in pixels].
    Indices refer to the original input order. Exact ties can have several
    equivalent assignments.
    """
    radius = float(radius)
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("Expected a finite nonnegative matching radius")
    p, r = _coordinates(points), _coordinates(refs)
    found_p = np.zeros(len(p), dtype=bool)
    found_r = np.zeros(len(r), dtype=bool)
    pairs = []
    if len(p) and len(r):
        if len(p) <= len(r):
            i, j = _assign(p, r, radius)
        else:
            j, i = _assign(r, p, radius)
        found_p[i] = found_r[j] = True
        errors = np.linalg.norm(p[i] - r[j], axis=1)
        pairs = sorted([int(a), int(b), float(e)] for a, b, e in zip(i, j, errors))
    return {
        "pairs": pairs,
        "unmatched_predictions": np.flatnonzero(~found_p).tolist(),
        "unmatched_references": np.flatnonzero(~found_r).tolist(),
        "summary": _summary(len(p), len(r), [item[2] for item in pairs]),
    }


def aggregate(matches):
    """Pool counts and all matched separations across independently matched fields."""
    predictions = references = 0
    errors = []
    for result in matches:
        predictions += result["summary"]["predictions"]
        references += result["summary"]["references"]
        errors.extend(pair[2] for pair in result["pairs"])
    return _summary(predictions, references, errors)
