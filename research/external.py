"""Measure an external Volume Cartographer executable on the same reference traces.

The independent tool uses no CT. TIFXYZ convention encodes each missing node
as the triplet (-1, -1, -1). Supply every anchor in the 81x81 or 9x9 patch.
"""

import argparse
import csv
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from benchmark import masks

from sheetpatch.mesh import normals


def original(bridge, xyz, mask):
    a = np.ascontiguousarray(xyz, dtype=np.float32).copy()
    a[mask] = -1.0
    start = time.perf_counter()
    binary = subprocess.run(
        [str(bridge.resolve()), *map(str, a.shape[:2])],
        input=a.tobytes(),
        stdout=subprocess.PIPE,
        check=True,
        timeout=600,
    ).stdout
    seconds = time.perf_counter() - start
    if len(binary) != a.nbytes + 4 or np.frombuffer(binary[:4], dtype=np.int32)[0] != mask.sum():
        raise RuntimeError("Wrong number of filled sites")
    filled = np.frombuffer(binary, dtype=np.float32, offset=4).reshape(a.shape)
    if (
        not np.array_equal(a[~mask], filled[~mask])
        or not np.isfinite(filled).all()
        or filled.min() < 0
    ):
        raise RuntimeError("Invalid baseline output")
    return filled, seconds


def record(args, kind, row):
    label = row["label"]
    result = args.output / f"{kind}-{label}.npz"
    if result.is_file():
        with np.load(result) as d:
            assert str(d["id"]) == row["id"]
        return
    mask, k = masks()[kind]
    with np.load(args.data / args.mode / (label + ".npz"), allow_pickle=False) as d:
        x = d["xyz"]
        assert json.loads(str(d["meta"]))["id"] == row["id"]
    target = x[::k, ::k]
    q, seconds = original(args.bridge, target, mask)
    delta = q[mask] - target[mask]
    n = normals(x, 1.2)[::k, ::k][mask]
    e = np.column_stack((np.abs((delta * n).sum(1)), np.linalg.norm(delta, axis=1)))
    temporary = result.with_suffix(".tmp")
    with temporary.open("wb") as out:
        np.savez_compressed(out, id=row["id"], error=e, time=seconds)
    temporary.replace(result)
    print(kind, label, round(seconds, 2), flush=True)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.data / (args.mode + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    # Each record can be resumed independently. Do not omit failed records.
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [pool.submit(record, args, kind, row) for kind in args.masks for row in rows]
        for job in tasks:
            job.result()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "holdout"])
    ap.add_argument("output", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--bridge", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument(
        "--masks", nargs="+", choices=list(masks()), default=["coarse", "small", "slit", "disk"]
    )
    run(ap.parse_args())
