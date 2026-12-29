"""CT stratum following via residual optical flow on a provisional chart."""

import numpy as np
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import factorized

from .mesh import ops


def flow(
    p,
    m,
    sig=(1.4, 1.4, 1.45),
    kernel=3.0,
    avg=2.0,
    ridge=0.13,
    stiff=6.0,
    screen=0.002,
    scale=1.0,
    squash=0.84,
    iters=1,
):
    r = gaussian_filter(p, sig)
    gy, gx, d = np.gradient(r)
    t = np.arange(r.shape[-1], dtype="f") - r.shape[-1] // 2
    terms = (gy * d, gx * d, d * d)
    k = ops(m.shape, m.tobytes())[2]
    z = stiff * k @ k + k + screen * sp.eye(k.shape[0])
    inv = factorized(z.tocsc())
    u = np.zeros(m.shape, "f")
    for i in range(iters):
        w = np.exp(-0.5 * ((t - u[..., None]) / kernel) ** 2)
        y, x, h = (gaussian_filter((w * v).sum(2), avg) for v in terms)
        denom = h + ridge * np.median(h[m]) + 0.001
        y, x = [squash * np.tanh((-a / denom) / squash) for a in (y, x)]
        source = -np.gradient(y, axis=0) - np.gradient(x, axis=1)
        u[m] = inv(scale * source[m])
    return u[m]
