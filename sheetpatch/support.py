"""Check local CT support on nonnegative scans. Not a proof of correctness."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .coarse import interpolate
from .mesh import normals, profiles


def support(visible, missing, ct, origin, step):
    dense = interpolate(visible, step) if step > 1 else visible
    mask = np.zeros(dense.shape[:2], bool)
    mask[::step, ::step] = missing
    if step > 1:
        mask = distance_transform_edt(~mask) <= step * 0.69
    distance = distance_transform_edt(~mask)
    inner = distance_transform_edt(mask)
    interior = inner >= max(1.0, 0.45 * inner.max())
    rim = (distance > 2) & (distance <= 9)
    p = profiles(ct, origin, dense, normals(dense), np.arange(-6, 7))
    if not np.isfinite(p[distance <= 10]).all():
        raise ValueError("Scan does not cover the support measurement")
    if (p[distance <= 10] < 0).any():
        raise ValueError("Expected nonnegative scan intensities")
    p = gaussian_filter(np.nan_to_num(p), (1.3, 1.3, 0.75))
    peak = p[..., 5:8].max(-1)
    central = float(np.median(peak[interior]))
    above = float(np.median(peak[rim]))
    lo, hi = np.percentile(p[distance <= 9], [5, 95])
    findings = []
    ratio = central / above if above > 0 else 0.0
    if ratio < 0.8:
        findings.append("Weak CT support in the proposed region")
    if hi - lo < 0.04 * max(above, 1.0e-8):
        findings.append("Insufficient contrast in the surrounding scan")
    # No physical claim about tears or ink follows from this heuristic.
    return {
        "ct_centre_to_rim": round(ratio, 5),
        "ct_centre_median": central,
        "ct_rim_median": above,
        "warnings": findings,
        "preview_only": bool(findings),
    }
