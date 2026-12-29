"""Retrieve just the two pinned public source files for the external comparison.

Run this separately if you want to reproduce the Volume Cartographer comparison.
Inspect the upstream files and license before building the local executable.
"""

import argparse
import hashlib
from pathlib import Path

import requests

REV = "9adb258d71716921549a73e20a0c6a15cc195cf9"
ROOT = "https://raw.githubusercontent.com/ScrollPrize/villa/" + REV + "/volume-cartographer/core/"
FILES = {
    "src/InpaintSurface.cpp": "098cc3f740eb9da327713fb226d2ed8e5c61ebf0100f875e3db165b587b7e376",
    "include/vc/core/util/InpaintSurface.hpp": "cd3e9812d0858eb04b46f1b2bbcb4a02f0a917bad30994c12c24695253dcc008",
}


def main(path):
    for name, digest in FILES.items():
        out = path / name
        if out.exists():
            data = out.read_bytes()
        else:
            r = requests.get(ROOT + name, timeout=45)
            r.raise_for_status()
            data = r.content
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Unexpected upstream file " + name)
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as f:
                f.write(data)
        print("Verified", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    main(parser.parse_args().destination)
