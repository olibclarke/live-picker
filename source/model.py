# SPDX-License-Identifier: AGPL-3.0-only
"""Small two-output fully convolutional picker. All coordinates are x,y in input pixels."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1280, 1024
STRIDE, OFFSET = 8, 3.5
ROWS, COLS = HEIGHT // STRIDE, WIDTH // STRIDE
PREPROCESS = "bin4-local21-invert-v1"
SEED = 418
STEPS = 160
CHANNELS = 24


class Picker(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 24, 5, padding=2), nn.SiLU(),
            nn.Conv2d(24, 24, 5, padding=2), nn.SiLU(),
            nn.Conv2d(24, 24, 5, padding=2), nn.SiLU(),
            nn.Conv2d(24, CHANNELS, 3, padding=1), nn.SiLU(),
        )
        self.head = nn.Conv2d(CHANNELS, 2, 1)

    def forward(self, x):
        return self.head(self.encoder(x))


def targets(labels, interior=None):
    """Return heatmaps and supervision weights. Unmarked pixels have zero loss.

    The support of a marked particle supplies local centre-offset supervision.
    Junk has a centre target of zero only in its inner region, no isolation label.
    """
    rows, cols = (ROWS, COLS) if interior is None else interior.shape
    if interior is not None and interior.dtype != np.bool_:
        raise ValueError("Junk interiors must be a boolean grid")
    y, x = np.mgrid[:rows, :cols].astype(np.float32) * STRIDE + OFFSET
    target = np.zeros((2, rows, cols), np.float32)
    weight = np.zeros_like(target)
    for px, py, kind in labels:
        d2 = (x - px)**2 + (y - py)**2
        if kind == "junk":
            weight[0, d2 <= 21**2] = 1
            continue
        if kind not in ("keep", "overlap"):
            raise ValueError(kind)
        inside = d2 <= 33**2
        heat = np.exp(-d2[inside] / (2 * 7.5**2))
        target[0, inside] = np.maximum(target[0, inside], heat)
        weight[0, inside] = 1
        near = d2 <= 10**2
        target[1, near] = float(kind == "keep")
        weight[1, near] = 1 if kind == "keep" else 3
    if interior is not None:
        # Never override a human mark or the supervised centre neighbourhood.
        weak = interior & (weight[0] == 0)
        weight[0, weak] = .2
    weight[0] *= 1 + 2 * target[0]
    weight /= np.maximum(weight.sum((1, 2), keepdims=True), 1)
    weight[1] *= .13
    return torch.from_numpy(target), torch.from_numpy(weight)


def native_targets(project_dir, exposures, masks, uid, labels, *,
                   exclusion_radius_A, labels_if_unconfigured=None):
    """Build native-grid supervision for a real exposure from human and CryoSPARC labels.

    No intensity fallback. The training/UI fixture remains synthetic. Adapt particle
    scale before using the prototype heatmap widths with a new specimen.
    """
    from cryosparc_masks import weak_negative_mask

    labels = list(labels)
    positives = [(x, y) for x, y, kind in labels if kind in ("keep", "overlap")]
    interior = weak_negative_mask(
        project_dir, exposures, masks, uid, positives_xy=positives,
        exclusion_radius_A=exclusion_radius_A, stride=STRIDE,
        labels_if_unconfigured=labels_if_unconfigured)
    return targets(labels, interior)


def save(model, path):
    with Path(path).open("wb") as f:
        np.savez(f, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def load(path, device="cpu"):
    model = Picker()
    with np.load(path, allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return model.eval().to(device)
