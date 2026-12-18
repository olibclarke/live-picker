# SPDX-License-Identifier: AGPL-3.0-only
"""Optional, label-only correction for false positives on a cached feature grid.

Fit a residual on marked centres. The update is affine so it can be folded
into both existing production heads without saving feature maps or examples.
"""
from collections import defaultdict
from copy import copy
import math

from scipy.spatial import cKDTree
import torch

from model import OFFSET, STRIDE


MAX_ANCHOR_CHANGE = .30  # logit units, at most .075 on the sigmoid scale
GUARD = 125.             # 1/4 diameter in the picker's 500 Å coordinate system


def _marked(features, labels, pix):
    """Read only explicitly marked grid cells. Positive centres take priority."""
    groups = defaultdict(lambda: ([], []))
    for (field, x, y), kind in labels.items():
        if kind not in ("keep", "overlap", "junk") or not 0 <= field < len(features):
            raise ValueError("Expected a labelled training centre")
        groups[field][kind == "junk"].append((x,y))
    pos, neg = [], []
    for field, (centres, rejects) in sorted(groups.items()):
        image = features[field]
        h, w, _ = image.shape
        if centres and rejects:
            distance = cKDTree(centres).query(rejects)[0]
            rejects = [xy for xy, d in zip(rejects, distance) if d*pix > GUARD]
        for points, rows in ((centres, pos), (rejects, neg)):
            if points:
                # Same centre convention as the pinned scores in Session.pin.
                indices = [(min(h-1,max(0,round((y-OFFSET)/STRIDE))),
                            min(w-1,max(0,round((x-OFFSET)/STRIDE)))) for x,y in points]
                idx = torch.tensor(indices, device=image.device)
                rows.append(image[idx[:,0],idx[:,1]])
    if not pos or not neg:
        return None
    return torch.cat(pos), torch.cat(neg)


def _ridge(x, y, penalty):
    """Use the smaller of the primal and dual systems for sparse annotations."""
    dual = len(x) < x.shape[1]
    gram = x @ x.T if dual else x.T @ x
    gram.diagonal().add_(penalty)
    solution = torch.linalg.solve(gram, y if dual else x.T @ y)
    return x.T @ solution if dual else solution


@torch.no_grad()
def correct_head(features, head, labels, pix):
    """Return a corrected affine centre-logit head and counts for the UI.

    features is a sequence of HWC cached fields. head is [weights..., bias].
    Pass only training decisions keyed by (field, x, y), with binned pixel
    coordinates and pix = binned Å per pixel times 500 / particle diameter.
    No refitting across edits is cumulative. Always pass the ordinary head.
    """
    if not math.isfinite(pix) or pix <= 0 or head.ndim != 1:
        raise ValueError("Expected positive sampling and a vector of affine coefficients")
    count = sum(kind == "junk" for kind in labels.values())
    stats = dict(rejected=count, used=0)
    if not count or count == len(labels):
        return head, stats
    marked = _marked(features, labels, pix)
    if marked is None:
        return head, stats
    positives, negatives = marked
    # An intercept chosen from the accepted centres gives them zero mean
    # displacement. Penalize score changes on their individual views too.
    centre = positives.mean(0)
    pos = positives - centre
    neg = negatives - centre
    logits = negatives @ head[:-1] + head[-1]
    # Pursue larger errors first. A confident reject already below the
    # minimum displayed DINO score needs no further downward push.
    residual = -(logits + 4.6).clamp(0., 5.)
    weight = ((logits + 2).sigmoid() / len(neg)).sqrt()
    # The last row regularizes the intercept. Each label class has bounded
    # total weight, so a field with many keeps cannot drown out one rejection.
    x = torch.cat((pos * (2 / math.sqrt(len(pos))), neg * weight[:,None], -.5 * centre[None]))
    y = torch.cat((head.new_zeros(len(pos)), residual * weight, head.new_zeros(1)))
    penalty = (.01 * (pos.square().sum(1).mean() + neg.square().sum(1).mean())).clamp_min(1e-4)
    delta = _ridge(x, y, penalty)
    # Limit movement of every keep and overlap even for conflicting labels.
    maximum = (pos @ delta).abs().amax()
    delta = delta * (MAX_ANCHOR_CHANGE / maximum.clamp_min(MAX_ANCHOR_CHANGE))
    updated = head + torch.cat((delta, -(centre @ delta).reshape(1)))
    if not torch.isfinite(updated).all():
        raise ValueError("Nonfinite rejection correction")
    stats["used"] = len(negatives)
    return updated, stats


@torch.no_grad()
def correct_frozen(head, features, labels, pix):
    """Fold the same logit residual into a frozen encoder's ridge coefficients."""
    base = torch.cat((head.beta, head.bias.reshape(1)-.5)) * 8
    adjusted, stats = correct_head(features, base, labels, pix)
    if not stats["used"]:
        return head, stats
    updated = copy(head)
    delta = (adjusted - base) / 8
    updated.beta = head.beta + delta[:-1]
    updated.bias = head.bias + delta[-1]
    return updated, stats
