"""Inference for one oriented CT chart."""

import numpy as np

from .geometry import reverse


def transform(a, i):
    if i & 1:
        a = np.flip(a, 0)
    if i & 2:
        a = np.flip(a, 1)
    if i & 4:
        a = np.swapaxes(a, 0, 1)
    return a


def restore(a, i):
    if i & 4:
        a = np.swapaxes(a, 0, 1)
    if i & 2:
        a = np.flip(a, 1)
    if i & 1:
        a = np.flip(a, 0)
    return a


def neural(c, net, ensemble=(0, 3, 5, 6, 8, 11, 13, 14)):
    """Average rotations and optional reversal of the chart normal.
    Rotations are grouped into fixed 64px windows with the gap at center.
    """
    pos = np.argwhere(c.mask)
    y, x = (pos.min(0) + pos.max(0)) // 2
    if max(np.ptp(pos, axis=0)) > 55:
        raise ValueError("Use gaps up to 56 nodes in each dimension")
    feature = np.pad(c.features, ((32, 32), (32, 32), (0, 0)))[y : y + 64, x : x + 64]
    rev = reverse(feature)
    batch = np.stack([transform(rev if i & 8 else feature, i) for i in ensemble])
    pred = net(batch)
    depth = []
    scale = []
    iy, ix = pos.T
    for i, a in zip(ensemble, pred):
        z = restore(a, i)[iy - y + 32, ix - x + 32]
        depth.append(z[:, 0] * (-1 if i & 8 else 1))
        scale.append(z[:, 1])
    sh = np.zeros_like(c.mask, dtype="f")
    risk = sh.copy()
    spread = sh.copy()
    sh[c.mask] = np.mean(depth, axis=0)
    risk[c.mask] = np.mean(scale, axis=0)
    spread[c.mask] = np.std(depth, axis=0)
    return sh, risk, spread
