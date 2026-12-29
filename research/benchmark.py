"""Fixed-mask evaluation on development and held-out scans, including abstentions."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from sheetpatch import engine
from sheetpatch.coarse import expand
from sheetpatch.geometry import chart
from sheetpatch.mesh import initialize, normals, profiles
from sheetpatch.portable import NumpyModel
from sheetpatch.predict import neural

LABELS = ("harmonic", "plate", "peak", "slope", "learned")


def masks():
    y, u = np.indices((81, 81)) - 40
    v = 0.75 * u + 0.661438 * y
    w = -0.661438 * u + 0.75 * y
    thin = (abs(w) <= 22) & (np.abs(v - 3 * np.sin(w / 6.5)) < 7.75)
    low = np.zeros((9, 9), bool)
    low[3:6, 3:6] = True
    return {
        "disk": (y * y + u * u <= 23**2, 1),
        "small": (y * y + u * u <= 10**2, 1),
        "slit": (thin, 1),
        "coarse": (low, 10),
    }


def local_peak(base, m, ct, origin):
    n = normals(base, 1.0)
    t = np.arange(-3, 3.1, 0.5)
    p = profiles(ct, origin, base, n, t, m)
    # Closest wins ties in a homogeneous profile. Smooth isolated offsets.
    order = np.argsort(abs(t), kind="stable")
    d = np.zeros(m.shape, dtype="f")
    d[m] = t[order[np.argmax(p[:, order], axis=1)]]
    r = base.copy()
    r[m] += n[m] * gaussian_filter(d, 1.0)[m, None]
    return r


def family(r, ct, origin, net):
    t0 = time.perf_counter()
    k = r.stride
    m = r.missing
    a = r.xyz
    res = {"harmonic": initialize(a, m, 1), "plate": initialize(a, m, 2)}
    res["peak"] = local_peak(res["plate"], m, ct, origin)
    t1 = time.perf_counter()
    b, holes = (a, m) if k == 1 else expand(a, m, k)[:2]
    c = chart(b, holes, ct, origin)

    def coarse(d):
        q = a.copy()
        q[m] = c.restore(d)[::k, ::k][m]
        return q

    res["slope"] = coarse(c.features[..., 29] * 2)
    t2 = time.perf_counter()
    depth, risk, _spread = neural(c, net)
    res["learned"] = coarse(depth)
    t3 = time.perf_counter()
    for h in res.values():
        assert np.isfinite(h).all() and np.array_equal(a[~m], h[~m])
    diagnostics = {}
    g = res["learned"]
    cells = m[:-1, :-1] | m[:-1, 1:] | m[1:, :-1] | m[1:, 1:]

    def reversed_against(b):
        dot = np.sum(engine.cross_norm(g) * engine.cross_norm(b), axis=-1)
        return int(np.sum((dot[cells] <= 0).any(axis=-1)))

    diagnostics["flips_plate"] = reversed_against(res["plate"])
    diagnostics["change_peak"] = np.linalg.norm(g[m] - res["plate"][m], axis=-1).max()
    diagnostics["depth_peak"] = np.max(np.abs(depth))
    status = "suggest"
    why = ""
    try:
        engine.check_result(res["learned"], res["plate"], m, r.steps, depth)
        if abs(depth).max() > 11:
            raise ValueError("large correction")
        low = g[m] - origin
        if (low < 0).any() or (low >= np.asarray(ct.shape)[::-1]).any():
            raise ValueError("Candidate leaves the CT region")
        from sheetpatch.support import support

        info = support(res["learned"], m, ct, origin, k)
        if info["preview_only"]:
            status = "preview"
    except ValueError as exc:
        why = str(exc)
        status = "refuse"
    diagnostics["cause"] = why
    # The candidate remains in the metrics even when the CLI withholds it.
    times = np.array([t1 - t0, t2 - t1, t3 - t1]) * 1000.0
    return res, status, times, risk[::k, ::k][m], diagnostics


def case(x, ct, origin, net, kind):
    mask, factor = masks()[kind]
    truth = x[::factor, ::factor]
    observed = truth.copy()
    observed[mask] = np.nan
    anchor = tuple(np.argwhere(mask)[0])
    selection = engine.select(observed, anchor)
    assert int(mask.sum()) == int(selection.missing.sum())
    family_results, status, elapsed, risk, diagnostics = family(selection, ct, origin, net)
    # Compute all reference features after inference. Never pass them into family().
    normal = normals(x, 1.2)[::factor, ::factor][mask]
    target = truth[selection.crop]
    incident = selection.missing
    face_mask = incident[:-1, :-1] | incident[:-1, 1:] | incident[1:, :-1] | incident[1:, 1:]
    ref = engine.cross_norm(target)
    for method, name in [("learned", "flips_trace"), ("plate", "plate_trace")]:
        dot = np.sum(engine.cross_norm(family_results[method]) * ref, axis=-1)
        diagnostics[name] = int((dot[face_mask] <= 0).any(axis=-1).sum())
    diagnostics["trace_fold"] = int(
        (np.sum(ref[..., 0, :] * ref[..., 1, :], axis=-1)[face_mask] <= 0).sum()
    )
    diagnostics["n_cells"] = int(face_mask.sum())
    errors = []
    for method in LABELS:
        coords = family_results[method]
        delta = coords[selection.missing] - truth[mask]
        distance = np.abs(np.sum(delta * normal, axis=-1))
        errors.append(np.column_stack((distance, np.linalg.norm(delta, axis=1))))
    return np.stack(errors, axis=0), status, elapsed, risk, diagnostics


def run(args):
    results = Path(args.output)
    results.mkdir(parents=True, exist_ok=False)
    mode = args.mode
    model = NumpyModel(args.model)
    with (Path(args.data) / (mode + ".csv")).open() as manifest:
        rows = list(csv.DictReader(manifest))
    if mode == "holdout":
        assert len(rows) == 128
    desc = {
        "labels": LABELS,
        "mode": mode,
        "model_sha256": hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
        "cases": [p["id"] for p in rows],
        "scrolls": [p["scroll"] for p in rows],
    }
    (results / "inputs.json").write_text(json.dumps(desc, indent=2) + "\n")
    for kind in masks():
        print(kind, len(rows), flush=True)
        groups = []
        flags = []
        times = []
        risk = []
        checks = []
        for i, row in enumerate(rows):
            label = row["label"]
            with np.load(Path(args.data) / mode / (label + ".npz"), allow_pickle=False) as d:
                x = d["xyz"]
                assert json.loads(str(d["meta"]))["id"] == row["id"]
            with np.load(Path(args.data) / "ct" / (label + ".npz"), allow_pickle=False) as f:
                v = f["ct"]
                o = f["origin"]
                assert str(f["patch"]) == row["id"]
            g, status, t, r, diag = case(x, v, o, model, kind)
            groups.append(g)
            flags.append(status)
            times.append(t)
            risk.append(r)
            checks.append(diag)
        e = np.stack(groups)
        np.savez_compressed(
            results / (kind + ".npz"),
            error=e,
            status=flags,
            times_ms=times,
            risk=risk,
            **{k: [x[k] for x in checks] for k in checks[0]},
        )
        print(
            "mean",
            np.mean(e[..., 0], (0, 2)).round(4),
            "p95",
            np.quantile(e[..., 0], 0.95, (0, 2)).round(4),
            flush=True,
        )
        print("status", dict(zip(*np.unique(flags, return_counts=True))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "holdout"])
    parser.add_argument("output")
    parser.add_argument("--model", default="sheetpatch/weights.npz")
    parser.add_argument("--data", default="data")
    run(parser.parse_args())
