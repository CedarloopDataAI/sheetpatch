"""Local interpolants and CT sampling for regular XYZ patch charts."""

from functools import lru_cache

import numpy as np
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse.linalg import splu


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def normals(v, s=1.0):
    """Partial derivatives of a complete chart, in voxel XYZ coordinates."""
    clean = gaussian_filter(v, (s, s, 0), mode="nearest") if s else v
    dy, dx = np.gradient(clean, axis=(0, 1))
    return unit(np.cross(dx, dy))


def profiles(ct, origin, v, n, ts, valid=None):
    """Trilinear samples along normals. Rows are positions and columns depths."""
    if valid is not None:
        v, n = v[valid], n[valid]
    p = (v - np.asarray(origin).astype("f"))[..., None, :] + n[..., None, :] * np.asarray(
        ts, dtype="f"
    )[:, None]
    return map_coordinates(
        ct,
        np.moveaxis(p[..., ::-1], -1, 0),
        output=np.float32,
        mode="constant",
        cval=np.nan,
        order=1,
        prefilter=False,
    )


def grid(shape):
    def diff(n):
        v = np.ones(n)
        return sp.diags([-v[1:], 2 * v, -v[1:]], [-1, 0, 1], format="csr")

    return sp.kronsum(diff(shape[1]), diff(shape[0]), format="csr")


@lru_cache(maxsize=6)
def ops(shape, key):
    mask = np.frombuffer(key, dtype=np.bool_)
    lap = grid(shape)
    k = lap[mask][:, mask].tocsc()
    j = lap[mask][:, ~mask].tocsr()
    bih = lap @ lap
    return (splu(k), j), (splu(bih[mask][:, mask].tocsc()), bih[mask][:, ~mask].tocsr()), k


def initialize(surface, mask, degree=2):
    """Solve the Dirichlet or clamped discrete thin-plate system on missing sites."""
    w = surface.copy().astype(np.float64)
    solver, cross = ops(mask.shape, mask.tobytes())[degree - 1]
    w[mask] = solver.solve(-(cross @ w[~mask]))
    return w.astype("f")
