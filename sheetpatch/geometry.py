"""Construct a chart from *only* observed mesh samples and signal from the scan."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, laplace

from .flow import flow
from .mesh import initialize, normals, profiles


@dataclass
class Chart:
    mask: np.ndarray
    plate: np.ndarray
    normal: np.ndarray
    features: np.ndarray

    def restore(self, shift):
        out = self.plate.copy()
        out[self.mask] += self.normal[self.mask] * shift[self.mask, None]
        return out


def chart(surface, mask, ct, origin):
    # Fail early for a crop that would extrapolate beyond the observed support.
    if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Missing binary inpainting region")
    if surface.shape != (*mask.shape, 3) or not np.isfinite(surface[~mask]).all():
        raise ValueError("A complete XYZ triplet is required for every exterior sample")
    if mask.sum() != mask[3:-3, 3:-3].sum():
        raise ValueError("Need three rows of intact surface around the hole")
    if ct.ndim != 3 or not np.isfinite(origin).all() or len(origin) != 3:
        raise ValueError("Expected a 3-D scan and XYZ origin")
    surface = surface.astype(np.float32, copy=True)
    surface[mask] = np.nan
    plate = initialize(surface, mask)
    local = plate - np.asarray(origin, dtype="f")
    normal = normals(local, 1.2)
    near = distance_transform_edt(~mask) <= 10
    ts = np.arange(-14, 15)
    samples = profiles(ct, origin, plate, normal, ts, near)
    valid = np.isfinite(samples).all(axis=-1)
    if not valid.all():
        raise ValueError(
            "Insufficient CT margin. Include the known ring plus 15 voxels of padding."
        )
    signal = np.zeros((*mask.shape, len(ts)), dtype="f")
    signal[near] = samples
    # Constant volumes make no contribution to slopes.
    delta = np.zeros(mask.shape, dtype="f")
    delta[mask] = flow(
        signal, mask, sig=(1.0, 1.0, 0.95), kernel=4.0, avg=2.1, stiff=7.0, scale=1.1
    )
    # Estimate a per-patch intensity scale, then remove the local normal baseline.
    centre = samples.mean(-1)
    centered = samples - centre[:, None]
    sigma = max(float(np.sqrt(np.mean(centered * centered))), 1.0e-3)
    a = np.zeros((*mask.shape, 32), dtype="f")
    a[near, :25] = centered[:, 2:-2] / sigma
    a[near, 25] = (centre - centre.mean()) / sigma
    a[..., 26] = near
    a[..., 27] = mask
    a[..., 28] = distance_transform_edt(mask) / 14.0
    a[..., 29] = delta / 2.0
    # Both signed curvature channels and displacement reverse with normal direction.
    for c, r in [(30, 1.0), (31, 3.0)]:
        blur = gaussian_filter(local, (r, r, 0))
        curve = np.stack([laplace(blur[..., j]) for j in range(3)], axis=-1)
        a[..., c] = np.sum(normal * curve, axis=-1) * near * (6 * r)
    return Chart(mask, plate, normal, a.clip(-5.0, 5.0))


def reverse(a):
    """Re-express the features along the opposite normal direction."""
    v = a.copy()
    v[..., :25] = a[..., 24::-1]
    v[..., 29:32] = -a[..., 29:32]
    return v
