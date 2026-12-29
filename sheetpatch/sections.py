"""Plot the *exported* mesh in CT cross-sections, using chart normals."""

import io

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt

from .coarse import interpolate
from .mesh import normals, profiles, unit


def sections(proposal, ct, origin):
    m = proposal.selection.missing
    k = proposal.selection.stride
    base, final = proposal.base, proposal.candidate
    if k > 1:
        base, final = [interpolate(v, k) for v in (base, final)]
    # Pick a genuinely missing node, including for concave or off-centre gaps.
    peak = np.unravel_index(distance_transform_edt(m).argmax(), m.shape)
    norm = normals(base, 1.2)
    for direction in (0, 1):
        loc = peak[direction]
        x = base.swapaxes(0, direction)[loc * k]
        u = norm.swapaxes(0, direction)[loc * k]
        q = final.swapaxes(0, direction)[loc * k]
        gap = m.swapaxes(0, direction)[loc]
        step = np.linalg.norm(np.diff(x, axis=0), axis=1)
        s = np.r_[0.0, np.cumsum(step)]
        if np.any(np.diff(s) < 0.01):
            raise ValueError("Degenerate mesh cross-section")
        p = np.linspace(0.0, s[-1], max(3, round(2 * s[-1])))

        def curve(y, s=s, p=p):
            return CubicSpline(s, y, axis=0)(p).astype("f")

        pos, n = curve(x), unit(curve(u))
        offset = np.sum((curve(q) - pos) * n, axis=-1)
        depths = np.linspace(-19, 19, 153)
        samples = profiles(ct, origin, pos, n, depths)
        knots = s[::k]
        shift = np.sum((q - x) * u, axis=-1)[::k]
        absolute = proposal.selection.crop[direction].start + loc
        yield (
            ("Row" if direction == 0 else "Column") + f" {absolute}",
            p,
            depths,
            samples.T,
            offset,
            knots[gap],
            shift[gap],
        )


def preview(proposal, ct, origin):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    fig = Figure(figsize=(11.8, 6.6), dpi=134, facecolor="#f7f5ef")
    FigureCanvasAgg(fig)
    title = (
        "Preview only   /   weak scan support"
        if proposal.report["preview_only"]
        else "Surface proposal"
    )
    fig.text(0.07, 0.927, title, size=19, weight="bold", color="#13242c")
    caption = (
        "No mesh written. Inspect the scan and intact boundary before editing."
        if proposal.report["preview_only"]
        else "Raw CT sampled along the interpolated surface normals. Check layer continuity in both directions."
    )
    fig.text(0.07, 0.876, caption, size=10, color="#394d52")
    fig.text(0.07, 0.813, "—  Thin plate", size=10, weight="bold", color="#9c4607")
    fig.text(0.24, 0.813, "—  Proposed surface", size=10, weight="bold", color="#006855")
    fig.text(0.475, 0.813, "●  Proposed mesh node", size=10, color="#006855")
    fig.text(0.93, 0.813, "Distances in scan voxels", ha="right", size=10, color="#4d5d64")
    for j, (label, s, depths, image, d, filled, shift) in enumerate(sections(proposal, ct, origin)):
        ax = fig.add_axes([0.10, 0.525 - 0.374 * j, 0.83, 0.225])
        lo, hi = np.nanpercentile(image, [1, 99])
        ax.imshow(
            image,
            origin="lower",
            extent=[0, s[-1], depths[0], depths[-1]],
            vmin=lo,
            vmax=hi,
            cmap="gray",
            interpolation="nearest",
            aspect="auto",
        )
        ax.axhline(0, color="#ff9d55", lw=1.5, ls="--")
        ax.plot(s, d, color="#00f5be", lw=1.35)
        ax.scatter(filled, shift, s=25, c="#00f5be", edgecolors="#042628", lw=0.6, zorder=4)
        ax.set_title(label, loc="left", size=10, color="#13242c", weight="bold")
        ax.set_ylabel("Normal offset", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_xticks(np.linspace(0, s[-1], 6), [f"{v:.0f}" for v in np.linspace(0, s[-1], 6)])
        ax.set_ylim(-19, 19)
    fig.text(
        0.1,
        0.058,
        "Position along the baseline curve.  Geometry proposal only. Verify the sheet visually before use.",
        size=9,
        color="#3a4f58",
    )
    out = io.BytesIO()
    fig.savefig(out, format="png")
    out.seek(0)
    with Image.open(out) as im:
        return im.convert("RGB")
