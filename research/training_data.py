"""Generate self-supervision from separate real CT charts by hiding known nodes."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from sheetpatch.geometry import chart


def shapes(x):
    y, u = np.indices(x.shape[:2]) - 40
    v = 0.75 * u + 0.661438 * y
    w = -0.661438 * u + 0.75 * y
    return {
        "small": y * y + u * u <= 10**2,
        "disk": y * y + u * u <= 23**2,
        "slit": ((w <= 22) & (w >= -22) & (np.abs(v - 3 * np.sin(w / 6.5)) < 7.75)),
    }


def draw_mask(seed, i):
    g = np.random.default_rng(seed)
    y, x = np.indices((81, 81)) - 40
    angle = g.uniform(-np.pi, np.pi)
    u = np.sin(angle) * y + np.cos(angle) * x
    v = np.cos(angle) * y - np.sin(angle) * x
    style = i % 8
    if style == 0:
        return shapes(x)["disk"]
    radius = g.uniform(12, 24)
    ox = g.uniform(-4, 4)
    oy = g.uniform(-4, 4)
    u -= ox
    v -= oy
    if style in (1, 6):
        z = (v + g.uniform(2, 4) * np.sin(u / g.uniform(4, 8))) / g.uniform(5, 12)
        mask = (np.abs(u) < g.uniform(17, 24)) & (np.abs(z) < 1)
    elif style in (2, 5):
        radius = g.uniform(9, 22)
        mask = (np.abs(u) < radius) & (np.abs(v) < radius * g.uniform(0.52, 0.99))
    else:
        if style == 7:
            radius = g.uniform(6, 13)
        alpha = np.arctan2(v, u)
        ring = radius * (
            1 + g.uniform(0.03, 0.17) * np.sin(g.integers(2, 6) * alpha + g.uniform(-3, 3))
        )
        mask = np.hypot(u, v * g.uniform(0.94, 1.45)) <= ring
    return mask & (np.maximum(abs(x), abs(y)) <= 26)


def save(args):
    f, mode, num = args
    name = f.stem
    out = Path("tensors") / mode / (name + ".npy")
    if out.exists():
        return name
    with np.load(f) as a:
        x = a["xyz"]
    with np.load(Path("data/ct") / f.name) as a:
        v, o = a["ct"], a["origin"]
    seed = int(sha256(("seed1/" + name).encode()).hexdigest()[:8], 16)
    masks = (
        list(shapes(x).values())
        if mode == "pilot"
        else [draw_mask(seed + i, i) for i in range(num)]
    )
    data = np.empty((len(masks), 64, 64, 33), dtype=np.float16)
    for j, m in enumerate(masks):
        r = x.copy()
        r[m] = np.nan
        c = chart(r, m, v, o)
        data[j, :, :, :32] = c.features[8:72, 8:72, :]
        # Kept separate from all inputs until a complete chart has been inferred.
        d = np.sum((x - c.plate) * c.normal, axis=-1)
        data[j, :, :, 32] = d[8:72, 8:72]
    assert np.isfinite(data).all()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".tmp").open("wb") as fp:
        np.save(fp, data)
    out.with_suffix(".tmp").replace(out)
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fit", "pilot"])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--num", type=int, default=14)
    parser.add_argument("--prefix", default="PHerc")
    opt = parser.parse_args()
    files = sorted((Path("data") / opt.mode).glob(opt.prefix + "*.npz"))
    cases = [(f, opt.mode, opt.num) for f in files]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=opt.jobs) as workers:
        for j, name in enumerate(workers.map(save, cases)):
            if (j + 1) % 20 == 0:
                print(j + 1, name, round(time.monotonic() - start, 2), flush=True)
    print("processed", len(files), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    main()
