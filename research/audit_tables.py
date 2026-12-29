"""Independent check of the published summaries with Python's standard library.

No CT files or project imports are needed. This check reconciles tabulated
means, wins, diagnostics, splits and identities. It cannot validate the traces
or reconstruct percentiles of individual nodes from patch averages.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, label):
    if not ok:
        raise ValueError(str(label))


def check(a, b):
    require(math.isclose(float(a), float(b), abs_tol=1e-6, rel_tol=1e-6), (a, b))


def indexed(rows):
    by_id = {(r["mask"], r["id"]): r for r in rows}
    require(len(rows) == len(by_id), "Duplicate case or mask")
    return by_id


def audit(folder, external=True):
    cfg = json.loads((ROOT / "research/training.json").read_text())
    result = json.loads((folder / "summary.json").read_text())
    weights = ROOT / "sheetpatch/weights.npz"
    require(hashlib.sha256(weights.read_bytes()).hexdigest() == result["model_sha256"], weights)
    used = set()
    ids = set()
    for which, label, n, scrolls in [
        ("fit", "train", 20, 10),
        ("pilot", "development", 20, 2),
        ("holdout", None, 32, 4),
    ]:
        m = table(folder / (which + ".csv"))
        count = Counter(x["scroll"] for x in m)
        require(len(count) == scrolls and set(count.values()) == {n}, count)
        require(used.isdisjoint(count), "Scroll is reused")
        used.update(count)
        for x in m:
            require(x["id"].startswith(x["scroll"] + "-") and x["id"] not in ids, x["id"])
            ids.add(x["id"])
        if label:
            require(sorted(x["label"] for x in m) == sorted(cfg[label]), label)
    groups = {x["id"]: x["scroll"] for x in m}
    require(set(groups.values()) == {"PHerc0175A", "PHerc0800", "PHerc1218", "PHerc1447"}, groups)
    primary = indexed(table(folder / "cases.csv"))
    sizes = {"disk": 1653, "small": 317, "slit": 681, "coarse": 9}
    require(set(primary) == {(k, i) for k in sizes for i in groups}, "Missing cases")
    if external:
        other = indexed(table(folder / "vs-vc.csv"))
        vs = json.loads((folder / "vs-vc.json").read_text())
        require(primary.keys() == other.keys(), "VC and SheetPatch case sets differ")
    for kind, size in sizes.items():
        rows = [primary[kind, i] for i in groups]
        r = result["results"][kind]
        require(r["nodes"] == size and len(rows) == r["n"] == 128, kind)
        require(Counter(x["status"] for x in rows) == r["status"], kind)
        for col in ["n_cells", "flips_trace", "flips_plate", "plate_trace", "trace_fold"]:
            check(sum(int(x[col]) for x in rows), r[col])
        for x in rows:
            require(x["scroll"] == groups[x["id"]], x["id"])
            check(float(x["plate_mae"]) - float(x["learned_mae"]), x["gain"])
            if external:
                y = other[kind, x["id"]]
                require((x["status"], x["scroll"]) == (y["status"], y["scroll"]), x["id"])
                check(float(y["vc_mae"]) - float(y["sheetpatch_mae"]), y["gain"])
                for s in ["mae", "euc", "above3", "p95", "p95_euc"]:
                    check(x["learned_" + s], y["sheetpatch_" + s])
        for name in [None] + sorted(set(groups.values())):
            q = r if name is None else r["per_scroll"][name]
            part = [x for x in rows if name is None or x["scroll"] == name]
            check(len(part), q["n"])
            for method, vals in q["methods"].items():
                for metric in ["mae", "above3", "euc"]:
                    v = [float(x[method + "_" + metric]) for x in part]
                    require(all(math.isfinite(a) and a >= 0 for a in v), method)
                    check(fmean(v), vals[metric])
            for base, suffix in [("plate", ""), ("slope", "_vs_slope")]:
                delta = [float(x[base + "_mae"]) - float(x["learned_mae"]) for x in part]
                check(fmean(delta), q["gain" + suffix])
                check(sum(a > 0 for a in delta), q["wins" + suffix])
            if external:
                e = vs[kind] if name is None else vs[kind]["per_scroll"][name]
                comp = [other[kind, x["id"]] for x in part]
                check(fmean(float(y["vc_mae"]) for y in comp), e["vc"]["mae"])
                check(fmean(float(y["gain"]) for y in comp), e["mean_gain"])
                check(sum(float(y["gain"]) > 0 for y in comp), e["wins"])
                check(1 - e["sheetpatch"]["mae"] / e["vc"]["mae"], e["reduction"])
        if kind == "disk":
            ranked = sorted(rows, key=lambda x: float(x["gain"]))
            for tag, i in [("worst", 0), ("middle", 64), ("best", -1)]:
                require(r["examples"][tag] == ranked[i]["id"], tag)
        print(kind, len(rows), "cases checked,", size * len(rows), "hidden sites")
    print(
        len(ids), "distinct source IDs from", len(used), "disjoint scroll IDs. VC checked", external
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=ROOT / "results")
    p.add_argument("--without-vc", action="store_true")
    args = p.parse_args()
    audit(args.folder, not args.without_vc)
