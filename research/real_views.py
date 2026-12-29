"""Regenerate the two PHerc0139 views without copying source meshes."""

import argparse
from pathlib import Path

from realcases import DIR

from sheetpatch.engine import propose, select
from sheetpatch.portable import NumpyModel
from sheetpatch.review import render_payload, write_review
from sheetpatch.storage import read_mesh, read_scan

CREDIT = (
    "CT excerpts, windowed and resampled · Angelotti, Parsons, Johnson, Dal Prà, Rudolph, "
    "Tafforeau, Mirone et al. Vesuvius Challenge, 2026. CC BY-NC 4.0 · "
    "github.com/ScrollPrize/open-data · No reference surface inside this gap."
)


def main(data, output):
    output.mkdir(exist_ok=True, parents=True)
    points, _ = read_mesh(data / "real" / DIR)
    model = NumpyModel(Path(__file__).resolve().parents[1] / "sheetpatch" / "weights.npz")
    for index, at in enumerate([(135, 73), (271, 246)], 1):
        region = select(points, at)
        ct, origin = read_scan(data / f"real{index}.npz", region)
        result = propose(region, ct, origin, model)
        r = result.report
        message = " · ".join(r["warnings"]) or "Inspect the trace across several slices"
        status = "Preview only" if r["preview_only"] else "Review required"
        detail = (
            f"{message}. Max change from thin plate {r['max_change_vs_plate_vox']:.2f} voxels. "
            "No hidden labels. The texture interpolates between coarse mesh nodes."
        )
        view = render_payload(
            f"PHerc0139  /  row {at[0]} · column {at[1]}",
            {"Thin plate": result.base, "SheetPatch": result.candidate},
            region.missing,
            region.stride,
            ct,
            origin,
            status,
            detail,
        )
        view["credit"] = CREDIT
        print(status, at, r["nodes"], r["stride"], detail)
        write_review(output / f"actual{index}.html", view)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    args = ap.parse_args()
    main(args.data, args.output)
