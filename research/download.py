"""Fetch a pinned snapshot of ten authorized ATLAS training shards, validate LFS checksums."""

import argparse
import hashlib
import json
from pathlib import Path

import requests

REV = "fabd0c5496d5584a5f4c5783ee60d471198e182f"
URL = f"https://huggingface.co/datasets/Qualzz20/ATLAS-15k/resolve/{REV}/"
SHARDS = json.loads(Path(__file__).with_name("atlas-sha256.json").read_text())
SETS = {"fit": [5, 6, 10, 12, 13, 17], "pilot": [0], "holdout": [3, 8, 15]}


def checksum(f, size, digest):
    with f.open("rb") as r:
        if f.stat().st_size != size or hashlib.file_digest(r, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected ATLAS file. Check {f} and remove it before retrying.")


def download(i):
    rel, size, digest = SHARDS[str(i)]
    if rel != f"data/train-{i:05d}-of-00018.parquet":
        raise ValueError("Wrong shard name")
    path = Path("data") / f"train{i:02d}.parquet"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(".part")
        with requests.get(URL + rel, stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            with temp.open("wb") as out:
                for block in response.iter_content(1 << 20):
                    if out.tell() + len(block) > size:
                        raise ValueError("Oversize response")
                    out.write(block)
        checksum(temp, size, digest)
        temp.replace(path)
    else:
        checksum(path, size, digest)
    print("verified", path, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=SETS)
    for number in SETS[ap.parse_args().mode]:
        download(number)
