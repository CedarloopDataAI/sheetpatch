"""Transfer a coarse regular grid to the CT scale, retaining the original nodes."""

import numpy as np
from scipy.ndimage import map_coordinates

from .mesh import initialize


def interpolate(low, stride):
    ny, nx = low.shape[:2]
    iy, ix = np.indices((1 + stride * (ny - 1), 1 + stride * (nx - 1)), dtype="f") / stride
    return np.stack(
        [map_coordinates(z, [iy, ix], order=3, mode="nearest") for z in low.transpose(2, 0, 1)],
        axis=-1,
    )


def expand(a, m, k=10, extra=0.9, degree=2):
    w = initialize(a, m, degree)
    b = interpolate(w, k)
    holes = np.zeros(b.shape[:2], bool)
    holes[::k, ::k] = m
    if extra > 0:
        # Chebyshev distance produces square support for a 3x3 window.
        from scipy.ndimage import distance_transform_cdt

        dist = distance_transform_cdt(~holes, metric="chessboard")
        holes = dist <= max(1, round(extra * k))
    holes[::k, ::k] = m
    return b, holes, w
