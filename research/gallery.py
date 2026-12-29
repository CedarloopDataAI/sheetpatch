"""Draw comparisons from the same held-out crops, with shared intensity limits."""

import argparse
from pathlib import Path

import numpy as np
from benchmark import masks
from examples import examples, source
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from sheetpatch.coarse import interpolate
from sheetpatch.mesh import normals, profiles
from sheetpatch.review import contrast, plane_lines, render_payload, write_review

CREDIT = (
    "CT derivatives · Angelotti, Parsons, Johnson, Dal Prà, Rudolph, Tafforeau, Mirone et al. "
    "Vesuvius Challenge, 2026 · CC BY-NC 4.0. ATLAS-15k reference · Samir Lerognon, MIT."
)
LABELS = ["Thin plate", "VC inpaint", "SheetPatch", "ATLAS trace"]
INK = ["#feb961", "#e595ff", "#7cffe0", "#cbd8ff"]
COLORS = ["#a14712", "#804594", "#006b59", "#404a60"]


def draw(path, title, models, mask, ct, origin, errs):
    """Rows show a texture, a true XY intersection and its trace-relative error."""
    trace = models[LABELS[-1]]
    z = int(np.rint(np.median(models[LABELS[0]][mask, 2])))
    frame = ct[z - int(origin[2])]
    p = trace[mask] - origin
    lo = p.min(0)[:2]
    hi = p.max(0)[:2]
    mid = (lo + hi) / 2
    # Keep 1:1 spatial aspect, using identical axes for all four methods.
    hw = max(60.0, max((hi - lo) / [2, 1.06]) + 8)
    hh = hw * 0.53
    gray = contrast(ct)
    fig = Figure(figsize=(14, 9.1), dpi=127, facecolor="#f6f6f1")
    FigureCanvasAgg(fig)
    fig.text(0.037, 0.943, title, fontsize=20, fontweight="bold", color="#152429")
    fig.text(
        0.037,
        0.903,
        f"Hidden disk   /   1,653 nodes   /   CT on surface, then XY at Z = {z:,}   /   identical intensity limits and axes across columns",
        fontsize=11,
        color="#36505b",
    )
    xs = [0.036, 0.27, 0.504, 0.738]
    th = normals(trace, 1.2)
    for col, (x, name) in enumerate(zip(xs, LABELS)):
        mesh = models[name]
        fig.text(x, 0.847, name, fontsize=14, fontweight="bold", color=COLORS[col])
        ax = fig.add_axes((x, 0.487, 0.22, 0.338))
        d = interpolate(mesh, 3)
        raw = profiles(ct, origin, d, normals(d, 3.6), [0])[..., 0]
        ax.imshow(
            raw,
            cmap="gray",
            vmin=gray[0],
            vmax=gray[1],
            interpolation="bilinear",
            extent=(-0.17, 80.17, 80.17, -0.17),
        )
        ax.contour(mask.astype(float), levels=[0.5], colors=[INK[col]], linewidths=0.95)
        ax.set_axis_off()
        ax = fig.add_axes((x, 0.289, 0.22, 0.18))
        ax.set_facecolor("#040d10")
        ax.imshow(frame, cmap="gray", vmin=gray[0], vmax=gray[1], interpolation="bilinear")
        ax.set_xlim(mid[0] - hw, mid[0] + hw)
        ax.set_ylim(mid[1] + hh, mid[1] - hh)
        curves = plane_lines(mesh - origin, z - origin[2])
        ax.add_collection(LineCollection(curves, colors="#071111", linewidths=2.5, alpha=0.85))
        ax.add_collection(LineCollection(curves, colors=INK[col], linewidths=1.55))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if col == 3:
            continue
        error = np.where(mask, np.abs(((mesh - trace) * th).sum(-1)), np.nan)
        ax = fig.add_axes((x, 0.075, 0.098, 0.15))
        ax.set_axis_off()
        a = ax.imshow(error, interpolation="nearest", vmin=0, vmax=3, cmap="inferno")
        ax.set_xlim(13, 67)
        ax.set_ylim(67, 13)
        fig.text(
            x + 0.10, 0.17, f"{errs[col]:.3f}", color=COLORS[col], fontsize=18, fontweight="bold"
        )
        fig.text(x + 0.10, 0.132, "mean error", fontsize=10, color="#394b50")
        fig.text(x + 0.10, 0.105, "in voxels", fontsize=10, color="#394b50")
    fig.text(0.739, 0.221, "Absolute normal error", fontsize=11, color="#152429", fontweight="bold")
    fig.text(0.739, 0.187, "Only missing nodes are scored.", fontsize=10, color="#36505b")
    cb = fig.colorbar(
        a,
        cax=fig.add_axes((0.739, 0.134, 0.209, 0.022)),
        orientation="horizontal",
        ticks=[0, 1, 2, 3],
    )
    cb.outline.set_visible(False)
    cb.ax.set_xticklabels(["0", "1", "2", "3+"])
    cb.ax.tick_params(colors="#36505b", labelsize=10)
    fig.text(
        0.037,
        0.03,
        "The colored outline bounds the gap. Lines show triangle intersections with a fixed scan slice. The ATLAS trace is an approximate reference.",
        fontsize=10,
        color="#36505b",
    )
    fig.savefig(path, facecolor=fig.get_facecolor())
    fig.clear()


def main(args):
    mask = masks()["disk"][0]
    args.output.mkdir(exist_ok=True, parents=True)
    for tag, row, record in examples(args.data, args.results):
        if args.only and tag not in args.only:
            continue
        trace, ct, origin = source(args.data, row)
        with np.load(args.frames / (tag + ".npz")) as f:
            assert str(f["label"]) == row["id"]
            models = dict(zip(LABELS, [f["plate"], f["vc"], f["learned"], trace]))
        error = []
        for mesh in list(models.values())[:-1]:
            assert np.array_equal(mesh[~mask], trace[~mask])
            error.append(float(np.abs(((mesh - trace) * normals(trace, 1.2)).sum(-1)[mask]).mean()))
        assert abs(error[0] - float(record["plate_mae"])) < 0.0001
        assert abs(error[2] - float(record["learned_mae"])) < 0.0001
        sec = {
            "best": "Largest improvement",
            "worst": "Largest regression",
            "middle": "Median example",
        }.get(tag, "Within-scroll median")
        name = sec + "  /  " + row["label"]
        print(name, np.round(error, 4), flush=True)
        notes = (
            "Mean absolute normal error in voxels. "
            + " · ".join(f"{k} {e:.3f}" for k, e in zip(LABELS, error))
            + ". The ATLAS trace is approximate. Compare at one slice, then move through the stack."
        )
        payload = render_payload(
            name, models, mask, 1, ct, origin, "Masked comparison", notes, axis=2
        )
        payload["credit"] = (
            CREDIT
            + " Views are resampled and windowed. Support and methods are documented in the repository."
        )
        draw(args.output / (tag + ".png"), name, models, mask, ct, origin, error)
        write_review(args.output / (tag + ".html"), payload)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frames", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--only", nargs="+")
    main(ap.parse_args())
