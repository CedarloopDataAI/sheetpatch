"""Read small, aligned public CT crops. Zarr v2 chunks are cached by URL.
Only supports the public OME-Zarr layout used here, no AWS credentials.
"""

import hashlib
import itertools
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local

import numpy as np
import requests
from numcodecs import get_codec

con = local()
base = Path("data") / "ct"


def fetch(u, limit):
    if not re.fullmatch(
        r"https://vesuvius-challenge-open-data\.s3(?:\.us-east-1)?\.amazonaws\.com/PHerc[A-Za-z0-9]+/volumes/[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*\.zarr/0/(?:\.zarray|[0-9]+[/.][0-9]+[/.][0-9]+)",
        u,
    ):
        raise ValueError(u)
    key = hashlib.sha256(u.encode()).hexdigest()
    d = base / "chunks" / key[:2]
    d.mkdir(parents=True, exist_ok=True)
    p = d / key
    if p.exists():
        return p.read_bytes()
    if not hasattr(con, "s"):
        con.s = requests.Session()
        con.s.trust_env = False
        con.s.headers["User-Agent"] = "CedarloopDataAI public CT surface experiment"
    for n in range(3):
        try:
            with con.s.get(u, timeout=(10, 40), allow_redirects=False, stream=True) as r:
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                if r.status_code != 200:
                    raise ValueError(r.status_code)
                b = r.raw.read(limit + 1)
                assert len(b) <= limit and len(b) == int(r.headers["Content-Length"])
            tmp = p.with_suffix(".part")
            tmp.write_bytes(b)
            tmp.replace(p)
            return b
        except (OSError, requests.RequestException):
            if n == 2:
                raise
            time.sleep(1.3 * (n + 1))


def crop(scan, lo, hi, pool):
    # Bounds are xyz, array indexing is zyx.
    m = json.loads(fetch(scan + "/.zarray", 16384))
    assert (
        m["zarr_format"] == 2
        and m["order"] == "C"
        and np.dtype(m["dtype"]) == np.uint8
        and not m.get("filters")
    )
    shape = np.array(m["shape"])
    c = np.array(m["chunks"])
    assert c.prod() <= 16777216 and np.min(c) >= 16
    l = np.maximum(lo[::-1], 0)
    h = np.minimum(hi[::-1], shape)
    assert np.all(h > l) and np.max(h - l) <= 391
    a = np.zeros(h - l, np.uint8)
    keys = list(itertools.product(*(range(x, y + 1) for x, y in zip(l // c, (h - 1) // c))))
    codec = m.get("compressor")

    def one(k):
        b = fetch(
            scan + "/" + m.get("dimension_separator", ".").join(map(str, k)),
            int(c.prod() * 1.1 + 4096),
        )
        if b is None:
            return
        if codec:
            b = get_codec(codec).decode(b)
        aa = np.frombuffer(b, np.uint8).reshape(tuple(c))
        start = np.array(k) * c
        u, v = np.maximum(l, start), np.minimum(h, start + c)
        cut = lambda delta: tuple(slice(int(x), int(y)) for x, y in zip(u - delta, v - delta))
        a[cut(l)] = aa[cut(start)]

    list(pool.map(one, keys))
    return a, l[::-1], len(keys)


def unpack(f):
    with np.load(f, allow_pickle=False) as data:
        return json.loads(str(data["meta"])), data["xyz"]


def run(f, pool):
    meta, x = unpack(f)
    out = base / (meta["label"] + ".npz")
    if out.exists():
        return
    # Derive crop bounds solely from the known perimeter. The entire inner
    # 55x55 square may be missing, including all hidden validation points.
    a = np.max(np.abs(np.indices(x.shape[:2]) - 40), axis=0)
    ring = x[(a >= 28) & (a <= 32)]
    lo = np.floor(ring.min(0)).astype(int) - 29
    hi = np.ceil(ring.max(0)).astype(int) + 30
    v, origin, n = crop(meta["scan"], lo, hi, pool)
    np.savez(out, ct=v, origin=origin, patch=meta["id"])
    print(meta["label"], n, v.shape, float(v.mean()).__round__(2), flush=True)


if __name__ == "__main__":
    import sys

    with ThreadPoolExecutor(max_workers=5) as pool:
        for f in map(Path, sys.argv[1:]):
            run(f, pool)
