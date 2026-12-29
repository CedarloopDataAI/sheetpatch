"""Render stand-alone scan sections for a local surface or a masked benchmark."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from .coarse import interpolate
from .engine import propose, select
from .mesh import normals, profiles
from .portable import NumpyModel
from .storage import read_mesh, read_scan


def plane_lines(a, z):
    """Intersect two triangles per cell with a constant-height plane, half-open at the top."""
    v00, v01, v10, v11 = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    triangles = np.stack([v00, v01, v10, v11, v10, v01], axis=2).reshape(-1, 3, 3)
    levels = triangles[:, :, 2] <= z
    use = levels.any(1) & ~levels.all(1)
    edges = triangles[use]
    sides = levels[use]
    cross = sides ^ np.roll(sides, -1, 1)
    i, j = np.nonzero(cross)
    start = edges[i, j]
    delta = edges[i, (j + 1) % 3] - start
    lam = (z - start[:, 2]) / delta[:, 2]
    p = start[:, :2] + delta[:, :2] * lam[:, None]
    return p.reshape(-1, 2, 2)


def png8(pixels):
    buf = io.BytesIO()
    Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def contrast(volume):
    lo, hi = np.percentile(volume[::2, ::2, ::2], [5, 99])
    return float(lo), float(max(hi, lo + 1))


def byte(samples, levels):
    lo, hi = levels
    return np.nan_to_num(np.clip((samples - lo) * (255 / (hi - lo)), 0, 255)).astype("u1")


def surface_map(surface, ct, origin, levels, up=3):
    """Sample along local normals on a dense parameter grid for visualisation."""
    dense = interpolate(surface, up)
    directions = normals(dense, 1.2 * up)
    offsets = np.arange(-3, 4)
    stack = profiles(ct, origin, dense, directions, offsets)
    return png8(byte(np.concatenate(stack.transpose(2, 0, 1), axis=0), levels))


def envelope(mask, k, up=3):
    ny, nx = (np.asarray(mask.shape) - 1) * k * up + 1
    yy, xx = np.indices((ny, nx), dtype="f") / (k * up)
    return map_coordinates(mask.astype("f"), [yy, xx], order=1) >= 0.5


def render_payload(name, models, mask, stride, ct, origin, status, notes="", axis=None):
    """Small derived views. Keep CT, paths and full mesh coordinates out of the document."""
    fields = [np.asarray(v, dtype="f") for v in models.values()]
    if not fields or not mask.any():
        raise ValueError("No selected region")
    if any(v.shape != (*mask.shape, 3) or not np.isfinite(v).all() for v in fields):
        raise ValueError("All meshes must be finite XYZ arrays on one grid")
    original = fields[0]
    if any(not np.array_equal(original[~mask], v[~mask]) for v in fields[1:]):
        raise ValueError("Input methods changed a known point")
    if stride < 1 or max(mask.shape) * stride > 220:
        raise ValueError("Unsupported view size")
    o = np.asarray(origin)
    if o.shape != (3,) or not np.array_equal(np.rint(o), o):
        raise ValueError("This view requires an integer XYZ origin")
    o = o.astype(int)
    x = original[mask]
    if axis is None:
        # A vertical scroll usually calls for XY. Flat examples need another cut.
        axis = 2 if np.ptp(x[:, 2]) >= 6 else int(np.argmax(np.ptp(x, axis=0)))
    order = [i for i in range(3) if i != axis] + [axis]
    # Change the coordinate order and the array axes together.
    volume = ct.transpose(tuple(2 - i for i in order[::-1]))
    origin_local = o[order]
    local = original[..., order] - origin_local
    centre = np.rint(np.median(local[mask], axis=0)).astype(int)
    first = max(0, int(np.floor(local[mask, 2].min())), centre[2] - 24)
    last = min(volume.shape[0] - 1, int(np.ceil(local[mask, 2].max())), centre[2] + 24)
    if first > last or not first <= centre[2] <= last:
        raise ValueError("Selected region outside the scan")
    lo = np.maximum(0, np.floor(local[mask].min(0)[:2]).astype(int) - 19)
    hi = np.minimum(volume.shape[:0:-1], np.ceil(local[mask].max(0)[:2]).astype(int) + 20)
    if np.any(hi <= lo):
        raise ValueError("No common section")
    layers = np.unique(np.rint(np.linspace(first, last, min(21, last + 1 - first))).astype(int))
    levels = contrast(ct)
    sprite = np.concatenate([volume[q, lo[1] : hi[1], lo[0] : hi[0]] for q in layers], axis=0)
    sections = []
    textures = []
    for mesh in fields:
        dense = interpolate(mesh, stride) if stride > 1 else mesh
        data = dense[..., order] - origin_local
        # Quantise to 1/50 pixel in scan coordinates. Raster centres sit half a pixel in.
        sections.append(
            [
                np.rint((plane_lines(data, z) - lo + 0.5) * 50).astype(int).ravel().tolist()
                for z in layers
            ]
        )
        textures.append(surface_map(dense, ct, o, levels))
    return dict(
        label=name,
        names=list(models),
        top=notes,
        status=status,
        count=int(mask.sum()),
        mask=png8(envelope(mask, stride).astype("u1") * 255),
        planes=sections,
        levels=(layers + origin_local[2]).tolist(),
        index=int(np.argmin(np.abs(layers - centre[2]))),
        axes="".join("XYZ"[i] for i in order),
        x0=int(origin_local[0] + lo[0]),
        y0=int(origin_local[1] + lo[1]),
        contrast=np.round(levels, 1).tolist(),
        scan=png8(byte(sprite, levels)),
        surfaces=textures,
        step=int(stride),
    )


def write_review(path, data):
    content = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    content = content.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    if template.count("__SHEET_DATA__") != 1:
        raise ValueError("Incomplete HTML template")
    with path.open("x", encoding="utf-8") as f:
        f.write(template.replace("__SHEET_DATA__", content))


def main():
    ap = argparse.ArgumentParser(description="Inspect one candidate in an offline HTML viewer")
    ap.add_argument("mesh", type=Path)
    ap.add_argument("--at", type=int, nargs=2, required=True, metavar=("ROW", "COL"))
    ap.add_argument("--scan", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--slope-only", action="store_true")
    args = ap.parse_args()
    out = args.output.resolve()
    if out.suffix.lower() != ".html" or any(
        out.is_relative_to(v.resolve()) for v in (args.mesh, args.scan)
    ):
        ap.error("Use a fresh .html file outside the inputs")
    if out.exists():
        ap.error("Output already exists")
    points, _ = read_mesh(args.mesh)
    region = select(points, args.at)
    ct, origin = read_scan(args.scan, region)
    model = None if args.slope_only else NumpyModel(Path(__file__).with_name("weights.npz"))
    proposal = propose(region, ct, origin, model)
    note = "Review the filled area against neighboring layers before using the coordinates."
    status = "Review required"
    if proposal.report["preview_only"]:
        status = "Preview only"
        note = " · ".join(proposal.report["warnings"]) + ". No geometry was exported."
    data = render_payload(
        f"Row {args.at[0]} · Column {args.at[1]}",
        {
            "Thin plate": proposal.base,
            "Slope" if model is None else "SheetPatch": proposal.candidate,
        },
        region.missing,
        region.stride,
        ct,
        origin,
        status,
        note,
    )
    write_review(out, data)


if __name__ == "__main__":
    main()
