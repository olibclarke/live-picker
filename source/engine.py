# SPDX-License-Identifier: AGPL-3.0-only
"""Regularized updates for the optional particle review head."""
import numpy as np
import torch
import torch.nn.functional as F
from model import CHANNELS, OFFSET, STRIDE

UPDATES = 5


def anchor_metric(features, seed):
    """Penalize changes to seed logits. Compute this small inverse once per encoder."""
    _, rows, cols, _ = features.shape
    indices = [min(rows-1, max(0, round((y-OFFSET)/STRIDE)))*cols
               + min(cols-1, max(0, round((x-OFFSET)/STRIDE))) for x, y, _ in seed]
    f = features[0].reshape(-1, CHANNELS).index_select(0, torch.tensor(indices, device=features.device))
    if f.device.type == 'mps':
        # Metal has no float64. Only transfer the seed features for the inverse.
        f = f.cpu()
    x = torch.cat((f.double(), torch.ones_like(f[:, :1])), 1)
    matrix = torch.eye(CHANNELS+1, device=f.device) + (10 / len(seed)) * (x.T @ x)
    return torch.linalg.inv(matrix).float().to(features.device)


def fit_head(features, base, edits, metric, reference=False, sigma=7.5, isolation=True):
    """Regularized adjustment to both 1x1 filters using marked locations only.

    Each row is (field, x, y, label) or (x, y, label) on field 1. Sample a 3x3 neighbourhood with
    continuous target displacement. Refit from the frozen base so relabelling
    does not count a decision twice. Junk supplies no isolation gradient.
    """
    if not edits:
        return base
    rows = []
    _, height, width, _ = features.shape
    for edit in edits:
        field, x, y, label = (0, *edit) if len(edit) == 3 else edit
        if not 0 <= field < len(features):
            raise ValueError("Invalid edit field")
        u, v = (x - OFFSET) / STRIDE, (y - OFFSET) / STRIDE
        for i in range(max(0, round(v)-1), min(height, round(v)+2)):
            for j in range(max(0, round(u)-1), min(width, round(u)+2)):
                d2 = ((i-v)**2 + (j-u)**2) * STRIDE**2
                heat = np.exp(-d2 / (2 * sigma**2))
                rows.append(((field*height+i)*width+j, heat if label != "junk" else 0.,
                             label == "keep", heat, heat if isolation and label != "junk" else 0.))
    a = torch.tensor(rows, dtype=torch.float32, device=base.device)
    f = features.reshape(-1, CHANNELS).index_select(0, a[:, 0].long())
    x = torch.cat((f, torch.ones_like(f[:, :1])), dim=1)
    # Bound the effective step by the weighted squared norm (per output).
    projected = x @ metric
    w = a[:, 3:] / (a[:, 3:].T @ (projected * x).sum(1)).clamp_min(1)
    head = base
    for _ in range(UPDATES):
        if reference:
            head = head.detach().requires_grad_(True)
            loss = (F.binary_cross_entropy_with_logits(x @ head, a[:, 1:3], reduction="none") * w).sum()
            grad, = torch.autograd.grad(loss, head)
            grad = metric.T @ grad
        else:
            grad = projected.T @ ((torch.sigmoid(x @ head) - a[:, 1:3]) * w)
        head = head.detach() - .6 * grad - .10 * (head.detach() - base)
    return head
