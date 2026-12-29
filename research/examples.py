"""Regenerate local comparison geometry for the seven examples chosen before scoring."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from benchmark import family, masks
from external import original

from sheetpatch.engine import select
from sheetpatch.portable import NumpyModel


def examples(data, results):
    with (data / "holdout.csv").open() as f:
        manifest = {p["id"]: p for p in csv.DictReader(f)}
    with (results / "cases.csv").open() as f:
        rows = [p for p in csv.DictReader(f) if p["mask"] == "disk"]
    assert len(rows) == len(manifest) == 128
    ordered = sorted(rows, key=lambda r: float(r["gain"]))
    main = [(k, ordered[j]) for k, j in [("worst", 0), ("middle", 64), ("best", 127)]]
    for scroll in sorted({r["scroll"] for r in rows}):
        group = [r for r in ordered if r["scroll"] == scroll]
        assert len(group) == 32
        main.append((scroll, group[16]))
    for label, rec in main:
        yield label, manifest[rec["id"]], rec


def source(data, row):
    name = row["label"] + ".npz"
    with np.load(data / "holdout" / name, allow_pickle=False) as f:
        assert json.loads(str(f["meta"]))["id"] == row["id"]
        truth = f["xyz"]
    with np.load(data / "ct" / name, allow_pickle=False) as f:
        assert str(f["patch"]) == row["id"]
        ct, o = f["ct"], f["origin"]
    return truth, ct, o


def rebuild(data, out, results, bridge):
    out.mkdir(exist_ok=True, parents=True)
    net = NumpyModel("sheetpatch/weights.npz")
    mask = masks()["disk"][0]
    for tag, row, record in examples(data, results):
        dest = out / (tag + ".npz")
        if dest.exists():
            with np.load(dest) as f:
                assert str(f["label"]) == row["id"]
            continue
        truth, ct, o = source(data, row)
        observed = truth.copy()
        observed[mask] = np.nan
        region = select(observed, (40, 40))
        arrays, status, *_ = family(region, ct, o, net)
        assert status == record["status"]
        complete = {}
        for key, est in arrays.items():
            full = observed.copy()
            full[region.crop] = est
            assert np.array_equal(full[~mask], truth[~mask])
            complete[key] = full
        print(tag, row["label"], "Volume Cartographer", flush=True)
        complete["vc"], t = original(bridge, truth, mask)
        print(tag, round(t, 2), "s", flush=True)
        np.savez_compressed(dest, label=row["id"], **complete)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--bridge", type=Path, required=True)
    a = p.parse_args()
    rebuild(a.data, a.out, a.results, a.bridge)
