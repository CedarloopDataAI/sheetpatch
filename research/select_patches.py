"""Select a reproducible split using only patch ID and coordinate validity.
Positions within a lattice patch are never selected by algorithm performance.
"""

import csv
import hashlib
import json
from pathlib import Path

import atlas
import numpy as np
from scipy.ndimage import minimum_filter


def key(s):
    return hashlib.sha256(("bridge-v1/" + s).encode()).hexdigest()


def choose(xyz):
    live = (xyz >= 0).all(2) & np.isfinite(xyz).all(2)
    spots = np.argwhere(minimum_filter(live, size=81, mode="constant", cval=0))
    if not len(spots):
        return
    iy, ix = spots[((spots - np.array(live.shape) / 2) ** 2).sum(1).argmin()]
    y, x = int(iy), int(ix)
    v = xyz[y - 40 : y + 41, x - 40 : x + 41]
    assert v.shape == (81, 81, 3)
    return y, x, v


FITTING = {
    5: ["PHerc0306B"],
    6: ["PHerc0343", "PHerc0358", "PHerc0483A"],
    10: ["PHerc0814", "PHerc0826"],
    12: ["PHerc0846A", "PHerc0846B"],
    13: ["PHerc1203"],
    17: ["PHerc1545"],
}


def select(i, n, folder):
    f = atlas.table(i)
    meta = f.read(columns=["id", "scroll", "3DINK_PRIZE_ALLOWED"]).to_pylist()
    names = FITTING.get(i, sorted({m["scroll"] for m in meta}))
    groups = {
        s: sorted(
            [k for k, m in enumerate(meta) if m["scroll"] == s and m["3DINK_PRIZE_ALLOWED"]],
            key=lambda j: key(meta[j]["id"]),
        )
        for s in names
    }
    count = {s: 0 for s in names}
    which = {k: (s, j) for s in names for j, k in enumerate(groups[s][: n * 2 + 2])}
    buf = {}
    for k, p, xyz in atlas.samples(i, which.keys()):
        entry = choose(xyz)
        if entry is not None:
            buf[which[k]] = k, p, entry
    for (s, j), (k, p, (y, x, v)) in sorted(buf.items()):
        if count[s] >= n:
            continue
        index = count[s]
        count[s] += 1
        label = s + "-" + str(index).zfill(3)
        rel = {
            "shard": i,
            "row": k,
            "id": p["id"],
            "scan": p["scan"],
            "scroll": s,
            "um": p["voxel_um"],
            "base_y": y - 40,
            "base_x": x - 40,
            "order": j,
            "key": key(p["id"]),
            "label": label,
        }
        np.savez(folder / (label + ".npz"), meta=json.dumps(rel, sort_keys=True), xyz=v)
        yield rel
    print(count, flush=True)


if __name__ == "__main__":
    import sys

    mode = sys.argv[1]
    files = {"pilot": [0], "holdout": [3, 8, 15], "fit": list(FITTING)}[mode]
    n = {"pilot": 20, "holdout": 32, "fit": 20}[mode]
    folder = Path("data") / mode
    folder.mkdir(exist_ok=True)
    rows = [r for i in files for r in select(i, n, folder)]
    with open("data/" + mode + ".csv", "w") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
