"""Command-line entry for the TIFXYZ geometry proposal tool."""

import argparse
import json
import sys
from pathlib import Path

from .engine import gaps, propose, select
from .portable import NumpyModel
from .storage import export, read_mesh, read_scan


def run(argv=None):
    p = argparse.ArgumentParser(
        prog="sheetpatch",
        description="Review an enclosed TIFXYZ gap using the corresponding CT signal.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser(
        "inspect", help="List interior components with a row and column to select each one."
    )
    inspect.add_argument("mesh", type=Path)
    solve = sub.add_parser(
        "propose", help="Generate a separate candidate for one hole. Never changes the input."
    )
    solve.add_argument("mesh", type=Path)
    solve.add_argument(
        "--at",
        type=int,
        nargs=2,
        metavar=("ROW", "COL"),
        required=True,
        help="Any missing node in the requested component, zero-based",
    )
    solve.add_argument(
        "--scan",
        type=Path,
        required=True,
        help="Local Z,Y,X NPY, NPZ crop or OME-Zarr level corresponding to the mesh",
    )
    solve.add_argument(
        "--out", type=Path, required=True, help="New output directory outside the source mesh"
    )
    solve.add_argument(
        "--slope-only",
        action="store_true",
        help="Use the analytic optical-flow estimate without learned refinement",
    )
    opt = p.parse_args(argv)
    xyz, meta = read_mesh(opt.mesh)
    if opt.command == "inspect":
        return {"shape": list(xyz.shape[:2]), "interior_components": list(gaps(xyz))}
    dest = opt.out.resolve()
    if dest.is_relative_to(opt.mesh.resolve()) or dest.is_relative_to(opt.scan.resolve()):
        raise ValueError("Keep the destination outside the input directories")
    if dest.exists():
        raise FileExistsError("Choose a fresh output directory")
    region = select(xyz, opt.at)
    ct, origin = read_scan(opt.scan, region)
    model = None if opt.slope_only else NumpyModel(Path(__file__).with_name("weights.npz"))
    result = propose(region, ct, origin, model)
    from .sections import preview

    look = preview(result, ct, origin)
    return export(opt.out, xyz, meta, result, origin, ct, look)


def main():
    try:
        print(json.dumps(run(), indent=2, allow_nan=False))
    except (ValueError, RuntimeError, KeyError, OSError, ImportError) as e:
        print(f"sheetpatch could not make this proposal. {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
