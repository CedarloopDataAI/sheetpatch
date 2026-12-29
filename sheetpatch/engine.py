"""Conservative single-gap selection, measurements and proposal generation."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects, label

from .coarse import expand
from .geometry import chart
from .mesh import initialize
from .predict import neural


def validity(xyz):
    """True at finite XYZ triplets in nonnegative CT index space."""
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.dtype.kind != "f":
        raise ValueError("Expected a floating point array of shape (height,width,3)")
    return np.all(np.isfinite(xyz) & (xyz >= 0), axis=-1)


def components(xyz):
    valid = validity(xyz)
    labs, _ = label(~valid, np.ones((3, 3), dtype="u1"))
    return labs, find_objects(labs)


def gaps(xyz):
    """Enumerate interior islands, without suggesting that they should all be filled."""
    labels, boxes = components(xyz)
    counts = np.bincount(labels.ravel())
    h, w = labels.shape
    for i, (y, x) in enumerate(boxes, 1):
        if y.start > 0 and x.start > 0 and y.stop < h and x.stop < w:
            row, col = np.argwhere(labels[y, x] == i)[0]
            yield {
                "row": int(y.start + row),
                "column": int(x.start + col),
                "count": int(counts[i]),
                "shape": [int(y.stop - y.start), int(x.stop - x.start)],
            }


def spacing(xyz):
    """Median physical edge lengths along the two parameter directions."""
    good = validity(xyz)
    result = []
    for axis in (0, 1):
        a = np.swapaxes(xyz, axis, 0)
        ok = np.swapaxes(good, axis, 0)
        d = a[1:] - a[:-1]
        lengths = np.linalg.norm(d[ok[1:] & ok[:-1]], axis=-1)
        if not len(lengths):
            raise ValueError("No observed edge to estimate mesh spacing")
        result.append(float(np.median(lengths)))
    return result


@dataclass
class Selection:
    crop: tuple
    missing: np.ndarray
    xyz: np.ndarray
    stride: int
    steps: list


def select(xyz, at):
    """Return a rectangular crop holding just the requested missing component."""
    labs, boxes = components(xyz)
    h, w = labs.shape
    r, c = at
    if not (0 <= r < h and 0 <= c < w):
        raise ValueError("Coordinate outside the mesh")
    j = labs[r, c]
    if not j:
        raise ValueError("The selected node is already valid")
    y, x = boxes[j - 1]

    def outer(axis, margin):
        return slice(axis.start - margin, axis.stop + margin)

    if min(y.start, x.start, h - y.stop, w - x.stop) < 3:
        raise ValueError("No extrapolation. The hole must have an intact border.")
    near = xyz[outer(y, 3), outer(x, 3)]
    steps = spacing(near)
    if min(steps) < 1.1 or max(steps) > 24.5 or max(steps) > min(steps) * 1.65:
        raise ValueError("Unsupported spacing or anisotropy. Check scan coordinates.")
    # The fitting charts have approximately two voxels per node.
    k = max(1, round(np.mean(steps) / 2.0))
    extra = min(k - 1, round(0.9 * k))
    span = max(y.stop - y.start - 1, x.stop - x.start - 1) * k + 2 * extra + 1
    if span > 56:
        raise ValueError("Gap exceeds the 56 node refinement window")
    margin = max(3, int(np.ceil((extra + 12) / k)))
    crop = outer(y, margin), outer(x, margin)
    if min(y.start, x.start, h - y.stop, w - x.stop) < margin:
        raise ValueError("Insufficient exterior samples for a CT collar")
    v = xyz[crop].copy()
    m = labs[crop] == j
    if not validity(v)[~m].all():
        raise ValueError("Another missing region intersects the collar")
    v[m] = np.nan
    return Selection(crop, m, v, k, steps)


def cross_norm(vertices):
    """Two oriented triangle areas on every chart cell, in voxel units."""
    p, q, r, s = vertices[:-1, :-1], vertices[:-1, 1:], vertices[1:, :-1], vertices[1:, 1:]
    return np.stack([np.cross(q - p, r - p), np.cross(r - s, q - s)], axis=2)


def check_result(result, plate, mask, steps, delta):
    if not validity(result).all():
        raise ValueError("Nonfinite or negative reconstructed point")
    if not np.array_equal(result[~mask], plate[~mask]):
        raise ValueError("Anchor drift")
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite CT displacement")
    new = cross_norm(result)
    before = cross_norm(plate)
    linked = mask[:-1, :-1] | mask[:-1, 1:] | mask[1:, :-1] | mask[1:, 1:]
    flipped = (new[linked] * before[linked]).sum(-1) <= 0
    if flipped.any():
        raise ValueError("Oriented triangle flipped relative to interpolant")
    # The reference interpolant itself can fold. Compare neighboring patches too.
    neighborhood = new.mean(axis=2)

    def folded(a, b):
        return np.any(np.sum(a * b, axis=-1) <= 0.0)

    if folded(new[linked, 0], new[linked, 1]):
        raise ValueError("Fold inside a repaired cell")
    for direction in (0, 1):
        z = neighborhood.swapaxes(0, direction)
        h = linked.swapaxes(0, direction)
        e = h[1:] | h[:-1]
        if folded(z[1:][e], z[:-1][e]):
            raise ValueError("Fold across a repaired cell boundary")
    positive = np.linalg.norm(new[linked], axis=-1) / np.prod(steps)
    if positive.min() < 0.18 or positive.max() > 3.5:
        raise ValueError("Suspiciously distorted triangle")
    dx = []
    for i in (0, 1):
        a = result.swapaxes(0, i)
        isnew = mask.swapaxes(0, i)
        e = np.linalg.norm((a[1:] - a[:-1])[isnew[1:] | isnew[:-1]], axis=-1)
        dx.extend(e / steps[i])
    if min(dx) < 0.33 or max(dx) > 2.25:
        raise ValueError("Large local change of grid spacing")
    return {
        "orientation_reversals_vs_plate": int(flipped.sum()),
        "min_edge_ratio": float(min(dx)),
        "max_edge_ratio": float(max(dx)),
        "min_area_ratio": float(positive.min()),
        "max_area_ratio": float(positive.max()),
    }


@dataclass
class Proposal:
    selection: Selection
    candidate: np.ndarray
    base: np.ndarray
    field: object
    shift: np.ndarray
    report: dict


def propose(s, ct, origin, model=None):
    """Propose coordinates on the **original grid**. All controls remain fixed."""
    m, k = s.missing, s.stride
    if k == 1:
        v, holes = s.xyz, m
    else:
        v, holes, _ = expand(s.xyz, m, k)
    ch = chart(v, holes, ct, origin)
    info = {
        "method": "slope",
        "stride": k,
        "spacing_yx": s.steps,
        "nodes": int(m.sum()),
        "top_left_rc": [a.start for a in s.crop],
        "review_required": True,
    }
    if model is None:
        shift = 2 * ch.features[..., 29]
    else:
        shift, risk, spread = neural(ch, model)
        info.update(
            method="learned",
            estimated_mae_p90_vox=float(np.quantile(risk[holes], 0.9)),
            transform_spread_p90_vox=float(np.quantile(spread[holes], 0.9)),
        )
    if np.max(np.abs(shift)) > 11.0:
        raise ValueError("Correction exceeds the measured normal support")
    dense = ch.restore(shift)
    base = s.xyz.copy()
    base[m] = initialize(s.xyz, m)[m]
    # Write only samples under the requested component. The upsampled grid is temporary.
    proposal = s.xyz.copy()
    proposal[m] = dense[::k, ::k][m]
    changed = np.linalg.norm(proposal[m] - base[m], axis=1)
    info.update(
        max_change_vs_plate_vox=float(changed.max()), mean_change_vs_plate_vox=float(changed.mean())
    )
    info.update(check_result(proposal, base, m, s.steps, shift))
    low = proposal[m] - origin
    if (low < 0).any() or (low >= np.asarray(ct.shape)[::-1]).any():
        raise ValueError("Candidate leaves the CT region")
    from .support import support

    info.update(support(proposal, m, ct, origin, k))
    return Proposal(s, proposal, base, ch, shift, info)
