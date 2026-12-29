"""Assemble the public static comparison page from the local case exports."""

import argparse
import csv
import json
import shutil
from pathlib import Path

PLOTS = ["middle", "worst", "best", "PHerc0175A", "PHerc0800", "PHerc1218", "PHerc1447"]
REAL = ["actual1", "actual2"]


def load(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build(views, results, output):
    labels = {v["id"]: v["label"] for v in load(results / "holdout.csv")}
    data = load(results / "cases.csv")
    assert len(labels) == 128 and len(data) == 512
    vc = {(v["mask"], v["id"]): float(v["vc_mae"]) for v in load(results / "vs-vc.csv")}
    assert len(vc) == 512
    cases = {}
    for v in data:
        group = cases.setdefault(v["mask"], [])
        group.append(
            [
                labels[v["id"]],
                *[float(v[m + "_mae"]) for m in ("plate", "slope", "harmonic", "peak", "learned")],
                v["status"],
                vc[v["mask"], v["id"]],
            ]
        )
    assert all(len(x) == 128 for x in cases.values()) and len(cases) == 4
    demo = (views / "actual2.html").read_text(encoding="utf-8")
    view = json.loads(demo.partition("const D=")[2].partition(";\nconst $")[0])
    assert view["names"] == ["Thin plate", "SheetPatch"] and view["axes"] == "XYZ"
    payload = dict(
        cases=cases, **{k: view[k] for k in ["index", "levels", "scan", "planes", "x0", "y0"]}
    )
    js = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("site.html").read_text(encoding="utf-8")
    assert template.count("__DEMO__") == 1
    output.mkdir(parents=True, exist_ok=False)
    for stem in PLOTS + REAL:
        shutil.copyfile(views / (stem + ".html"), output / (stem + ".html"))
    for stem in PLOTS:
        shutil.copyfile(views / (stem + ".png"), output / (stem + ".png"))
    (output / "index.html").write_text(template.replace("__DEMO__", js), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("views", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--results", type=Path, default=Path("results"))
    a = p.parse_args()
    build(a.views, a.results, a.output)
