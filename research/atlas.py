"""Yield selected ATLAS XYZ patches only when the dataset eligibility field is true."""

from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def path(i):
    return Path("data") / f"train{i:02d}.parquet"


def table(i):
    return pq.ParquetFile(path(i))


def inspect(i):
    f = table(i)
    cols = ["id", "scroll", "scan", "voxel_um", "area_cm2", "3DINK_PRIZE_ALLOWED"]
    meta = f.read(columns=cols).to_pylist()
    print(i, f.num_row_groups, len(meta), Counter(r["scroll"] for r in meta if r[cols[-1]]))
    print(meta[0]["scan"])


def samples(i, rows):
    k = 0
    for batch in table(i).iter_batches(batch_size=16):
        for pos in range(len(batch)):
            if k in rows:
                p = {
                    s: batch.column(s)[pos].as_py()
                    for s in ["id", "scroll", "scan", "area_cm2", "voxel_um", "3DINK_PRIZE_ALLOWED"]
                }
                if p["3DINK_PRIZE_ALLOWED"]:
                    xyz = np.stack(
                        [np.asarray(batch.column(s)[pos].as_py(), dtype=np.float32) for s in "xyz"],
                        -1,
                    )
                    yield k, p, xyz
            k += 1
        if k > max(rows):
            break


if __name__ == "__main__":
    import sys

    for x in sys.argv[1:]:
        inspect(int(x))
