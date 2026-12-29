"""Summarize every benchmarked case. Bootstrap patches within each scroll."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

DRAWS = 10000
SEED = 118933


def stats(a):
    z = a[..., 0]
    return {
        "mae": float(z.mean()),
        "p95": float(np.quantile(z, 0.95)),
        "above3": float((z > 3.0).mean()),
        "euc": float(a[..., 1].mean()),
        "p95_euc": float(np.quantile(a[..., 1], 0.95)),
    }


def interval(benefit, groups):
    rng = np.random.default_rng(SEED)
    n = len(groups)
    samples = np.zeros(DRAWS, dtype=float)
    for scroll in np.unique(groups):
        block = benefit[groups == scroll]
        samples += rng.choice(block, (DRAWS, len(block)), replace=True).sum(1) / n
    return np.quantile(samples, [0.025, 0.975]).tolist()


def summary(a, scrolls, labels):
    p = labels.index("plate")
    j = labels.index("learned")
    k = labels.index("slope")
    gain = (a[:, p, :, 0] - a[:, j, :, 0]).mean(-1)
    vs_slope = (a[:, k, :, 0] - a[:, j, :, 0]).mean(-1)
    ge = (a[:, p, :, 1] - a[:, j, :, 1]).mean(-1)
    result = {l: stats(a[:, i]) for i, l in enumerate(labels)}
    return {
        "methods": result,
        "n": len(a),
        "nodes": int(a.shape[2]),
        "reduction": float(1.0 - result["learned"]["mae"] / result["plate"]["mae"]),
        "gain": float(gain.mean()),
        "ci": interval(gain, scrolls),
        "wins": int((gain > 0).sum()),
        "ties": int((gain == 0).sum()),
        "gain_euc": float(ge.mean()),
        "ci_euc": interval(ge, scrolls),
        "gain_vs_slope": float(vs_slope.mean()),
        "ci_vs_slope": interval(vs_slope, scrolls),
        "wins_vs_slope": int((vs_slope > 0).sum()),
    }


def summarize(folder):
    m = json.loads((folder / "inputs.json").read_text())
    scrolls = np.array(m["scrolls"])
    labels = m["labels"]
    rows = []
    result = {}
    for g in ("disk", "small", "slit", "coarse"):
        with np.load(folder / (g + ".npz"), allow_pickle=False) as record:
            z = {key: record[key] for key in record.files}
            a = z["error"].astype(float)
            if not np.isfinite(a).all() or len(a) != len(scrolls) or len(a[0]) != len(labels):
                raise ValueError("Nonfinite or missing predictions")
            block = summary(a, scrolls, labels)
            block["per_scroll"] = {
                str(s): summary(a[scrolls == s], scrolls[scrolls == s], labels)
                for s in np.unique(scrolls)
            }
            block["status"] = dict(Counter(map(str, z["status"])))
            block["mean_ms"] = z["times_ms"].mean(0).tolist()
            for key in ("flips_plate", "flips_trace", "plate_trace", "trace_fold", "n_cells"):
                block[key] = int(z[key].sum())
            for key in ("change_peak", "depth_peak"):
                block[key] = float(z[key].max())
            block["cases_depth_gt11"] = int((z["depth_peak"] > 11).sum())
            j = labels.index("learned")
            p = labels.index("plate")
            gains = (a[:, p, :, 0] - a[:, j, :, 0]).mean(-1)
            order = np.argsort(gains, kind="stable")
            block["examples"] = {
                x: m["cases"][int(i)]
                for x, i in zip(["worst", "middle", "best"], order[[0, len(order) // 2, -1]])
            }
            block["largest_losses"] = [
                {"id": m["cases"][i], "loss": float(-gains[i])} for i in order[:5] if gains[i] < 0
            ]
            block["suggested_n"] = int((z["status"] == "suggest").sum())
            result[g] = block
            for i, key in enumerate(m["cases"]):
                row = {
                    "id": key,
                    "scroll": scrolls[i],
                    "mask": g,
                    "status": z["status"][i],
                    "cause": z["cause"][i],
                    "gain": gains[i],
                    "gain_euc": (a[i, p, :, 1] - a[i, j, :, 1]).mean(),
                    "risk_mean": z["risk"][i].mean(),
                    "risk_p90": np.quantile(z["risk"][i], 0.9),
                }
                for column in (
                    "flips_plate",
                    "flips_trace",
                    "plate_trace",
                    "trace_fold",
                    "n_cells",
                    "depth_peak",
                    "change_peak",
                ):
                    row[column] = z[column][i]
                for q, label in enumerate(labels):
                    row.update({label + "_" + key: value for key, value in stats(a[i, q]).items()})
                rows.append(row)
    return {
        "mode": m["mode"],
        "model_sha256": m["model_sha256"],
        "bootstrap_draws": DRAWS,
        "seed": SEED,
        "results": result,
    }, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    summary_table, rows = summarize(args.folder)
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary_table, allow_nan=False, indent=2) + "\n"
    )
    with (args.output / "cases.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, s in summary_table["results"].items():
        print(
            name,
            round(s["gain"], 5),
            np.round(s["ci"], 5),
            s["wins"],
            s["status"],
            s["flips_trace"],
        )
