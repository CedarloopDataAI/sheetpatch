"""Compare the external geometry baseline using the same sites and bootstrap groups."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from benchmark import masks
from report import interval, stats


def compare(vc, errors, groups):
    diff = (vc - errors).mean(axis=1)
    return {
        "patches": len(vc),
        "vc": stats(vc),
        "sheetpatch": stats(errors),
        "mean_gain": float(diff[:, 0].mean()),
        "ci": interval(diff[:, 0], groups),
        "wins": int((diff[:, 0] > 0).sum()),
        "ties": int((diff[:, 0] == 0).sum()),
        "reduction": float(1 - errors[..., 0].mean() / vc[..., 0].mean()),
        "mean_gain_euclidean": float(diff[:, 1].mean()),
        "ci_euclidean": interval(diff[:, 1], groups),
    }


def collect(held, folder, data, kinds):
    prov = json.loads((held / "inputs.json").read_text())
    with (data / "holdout.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["id"] for r in rows}) == 128
    assert [r["id"] for r in rows] == prov["cases"]
    assert [r["scroll"] for r in rows] == prov["scrolls"]
    groups = np.array(prov["scrolls"])
    result = {}
    table = []
    for kind in kinds:
        samples = int(masks()[kind][0].sum())
        with np.load(held / (kind + ".npz"), allow_pickle=False) as case:
            sp = case["error"][:, prov["labels"].index("learned")].astype(float)
            flags = case["status"]
        baseline = []
        assert sp.shape == (128, samples, 2)
        for r, pred, status in zip(rows, sp, flags, strict=True):
            with np.load(folder / (kind + "-" + r["label"] + ".npz"), allow_pickle=False) as q:
                assert str(q["id"]) == r["id"]
                err = q["error"].astype(float)
                assert err.shape == pred.shape and np.isfinite(err).all() and (err >= 0).all()
                assert np.all(err[:, 0] <= err[:, 1] + 1e-5)
                baseline.append(err)
                rec = {
                    "id": r["id"],
                    "scroll": r["scroll"],
                    "mask": kind,
                    "status": status,
                    "vc_seconds": float(q["time"]),
                }
                rec.update({"vc_" + k: v for k, v in stats(err).items()})
                rec.update({"sheetpatch_" + k: v for k, v in stats(pred).items()})
                rec["gain"] = float((err[:, 0] - pred[:, 0]).mean())
                table.append(rec)
        vc = np.stack(baseline)
        result[kind] = compare(vc, sp, groups)
        result[kind]["per_scroll"] = {
            str(s): compare(vc[groups == s], sp[groups == s], groups[groups == s])
            for s in np.unique(groups)
        }
        v = result[kind]
        print(
            kind,
            round(v["vc"]["mae"], 4),
            round(v["sheetpatch"]["mae"], 4),
            round(v["reduction"] * 100, 1),
            v["wins"],
            np.round(v["ci"], 4),
        )
    return result, table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("held", type=Path)
    p.add_argument("external", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--masks", nargs="+", choices=list(masks()), default=list(masks()))
    args = p.parse_args()
    detail, rows = collect(args.held, args.external, args.data, args.masks)
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "vs-vc.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (args.output / "vs-vc.json").open("x") as f:
        json.dump(detail, f, allow_nan=False, indent=2)
        f.write("\n")
