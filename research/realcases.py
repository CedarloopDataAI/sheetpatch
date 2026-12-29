"""Public, unlabeled research case. No inference from any hidden ATLAS trace."""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import tifffile
from fetch_ct import crop
from scipy.ndimage import binary_fill_holes, find_objects, label

base = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def object_s3(k):
    assert (
        re.fullmatch(
            r"PHerc[0-9AB]+/segments/[A-Za-z0-9_.-]+/mesh/[A-Za-z0-9_.-]+\.tifxyz/(?:meta\.json|[xyz]\.tif)",
            k,
        )
        and ".." not in k
    )
    f = Path("data/real") / k
    if not f.is_file():
        f.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(base + k, stream=True, allow_redirects=False, timeout=35) as r:
            r.raise_for_status()
            assert r.status_code == 200 and int(r.headers["Content-Length"]) < 24000000
            b = r.content
            assert len(b) == int(r.headers["Content-Length"])
            f.write_bytes(b)
    return f


SCAN = (
    base.replace(".us-east-1", "")
    + "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0"
)
DIR = "PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20250728140407-9.362um.tifxyz/"


def main():
    object_s3(DIR + "meta.json")
    xyz = np.stack([tifffile.imread(object_s3(DIR + a + ".tif")) for a in "xyz"], -1)
    valid = (xyz >= 0).all(-1)
    lab, count = label(binary_fill_holes(valid) ^ valid)
    assert count == 2
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, (yr, xr) in enumerate(find_objects(lab), 1):
            y, x = yr.start + 1, xr.start + 1
            assert yr.stop - yr.start == xr.stop - xr.start == 3
            a = xyz[y - 4 : y + 5, x - 4 : x + 5].copy()
            mask = (a < 0).any(axis=2)
            assert mask.sum() == 9
            lo = np.floor(a[~mask].min(axis=0)).astype(int) - 28
            hi = np.ceil(a[~mask].max(axis=0)).astype(int) + 29
            v, o, n = crop(SCAN, lo, hi, pool)
            print(i, y, x, v.shape, o, n, v.mean(), flush=True)
            np.savez(f"data/real{i}.npz", ct=v, xyz=a, origin=o, center=[y, x])


if __name__ == "__main__":
    main()
