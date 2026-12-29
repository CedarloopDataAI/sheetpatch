"""Post hoc spatial check of distances between reference nodes of distinct patches.

Compute the exact closest pair across all selected patches within each test scan.
Skip pairs only when the distance between their bounding boxes already exceeds
a measured minimum. This check is separate from the predictive evaluation.
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def closest(x):
    lo = x.min(axis=1)
    hi = x.max(axis=1)
    pairs = []
    for i, j in itertools.combinations(range(len(x)), 2):
        delta = np.maximum(np.maximum(lo[i] - hi[j], lo[j] - hi[i]), 0)
        pairs.append((np.linalg.norm(delta), i, j))
    best = (float("inf"), None, None)
    for lower, i, j in sorted(pairs):
        if lower > best[0]:
            break
        d = cKDTree(x[i]).query(x[j])[0]
        best = min(best, (float(d.min()), i, j))
    return best


def main(data):
    with (data / "holdout.csv").open() as f:
        rows = list(csv.DictReader(f))
    disk = np.hypot(*(np.indices((81, 81)) - 40)) <= 23
    for scroll in sorted({r["scroll"] for r in rows}):
        group = [r for r in rows if r["scroll"] == scroll]
        assert len(group) == 32 and len({r["scan"] for r in group}) == 1
        labels = [r["label"] for r in group]
        patches = []
        for name in labels:
            with np.load(data / "holdout" / (name + ".npz")) as a:
                patches.append(a["xyz"].astype(float))
        v = np.stack(patches)
        for kind, points in [("disk", v[:, disk]), ("full", v.reshape(32, -1, 3))]:
            gap, i, j = closest(points)
            print(kind, labels[i], labels[j], round(gap, 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    main(p.parse_args().data)
