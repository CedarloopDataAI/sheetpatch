"""Small I/O boundary. Input meshes are always read-only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from .engine import validity


def read_mesh(folder):
    d = Path(folder)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or meta.get("format", "tifxyz") != "tifxyz":
        raise ValueError("Expected TIFXYZ metadata")
    scale = np.asarray(meta.get("scale", []))
    if scale.shape != (2,) or not np.isfinite(scale).all() or min(scale) <= 0:
        raise ValueError("Supply the original two positive TIFXYZ scale factors")
    planes = []
    for a in "xyz":
        v = tifffile.imread(d / (a + ".tif"))
        if v.dtype.kind != "f" or v.dtype.itemsize not in (4, 8) or v.ndim != 2:
            raise ValueError("Planes must be 2-D floating point TIFF files")
        if planes and (v.dtype != planes[0].dtype or v.shape != planes[0].shape):
            raise ValueError("XYZ shapes and data types must match")
        planes.append(v)
    return np.stack(planes, axis=-1), meta


def read_scan(path, selection):
    """Load an explicit small local crop, or a window of a local, single-scale array."""
    p = Path(path)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as a:
            ct, origin = a["ct"], a["origin"]
        if ct.ndim != 3 or origin.shape != (3,) or ct.dtype.kind not in "uif":
            raise ValueError("Expected ct[Z,Y,X] and origin[X,Y,Z]")
        return ct, origin.astype(float)
    if p.suffix == ".npy":
        array = np.load(p, mmap_mode="r", allow_pickle=False)
    elif p.is_dir():
        import zarr

        array = zarr.open_array(str(p), mode="r")
    else:
        raise ValueError("Use a local NPZ crop, NPY volume or OME-Zarr array directory")
    if array.ndim != 3 or array.dtype.kind not in "uif":
        raise ValueError("Select one numeric 3-D array, in Z,Y,X order")
    points = selection.xyz[~selection.missing]
    low = np.maximum(0, np.floor(points.min(0)).astype(int) - 32)
    high = np.minimum(array.shape[::-1], np.ceil(points.max(0)).astype(int) + 33)
    if np.any(high <= low) or np.max(high - low) > 504:
        raise ValueError("Unexpected crop dimensions. Confirm scan ID, level and orientation")
    region = tuple(slice(a, b) for a, b in zip(low[::-1], high[::-1]))
    return np.asarray(array[region]), low


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).view("u1")).hexdigest()


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def export(target, input_xyz, meta, proposal, origin, ct, preview):
    target = Path(target)
    s = proposal.selection
    updated = input_xyz.copy()
    updated[s.crop][s.missing] = proposal.candidate[s.missing]
    edits = np.zeros(input_xyz.shape[:2], bool)
    edits[s.crop] = s.missing
    if array_hash(input_xyz[~edits]) != array_hash(updated[~edits]):
        raise RuntimeError("An input node outside the requested component changed")
    if validity(input_xyz)[edits].any() or not validity(updated)[edits].all():
        raise RuntimeError("Output edits do not match the missing component")
    # Geometry only. Drop cached areas, normals, textures and stale file references.
    points = updated[validity(updated)]
    geometry = {
        "format": "tifxyz",
        "type": "seg",
        "uuid": "proposal",
        "scale": meta["scale"],
        "bbox": [points.min(0).tolist(), points.max(0).tolist()],
    }
    details = {
        **proposal.report,
        "input_xyz_sha256": array_hash(input_xyz),
        "output_xyz_sha256": array_hash(updated),
        "ct_crop_xyz_origin": np.asarray(origin).tolist(),
        "ct_crop_zyx_shape": list(ct.shape),
        "ct_crop_sha256": array_hash(ct),
        "other_invalid_nodes": int((~validity(updated)).sum()),
        "coordinate_space": "XYZ in CT voxels. Rows and columns start at zero.",
        "scope": "Candidate geometry only. Inspect sections before use. No annotations transferred.",
    }
    # The destination may never be an existing directory, including the input.
    target.mkdir(exist_ok=False, parents=False)
    if details["preview_only"]:
        # The section helps an annotator decide where to look.
        details.pop("output_xyz_sha256")
        dump(target / "report.json", details)
        preview.save(target / "sections.png")
        return details
    out = target / "proposal.tifxyz"
    out.mkdir()
    for i, a in enumerate("xyz"):
        tifffile.imwrite(
            out / (a + ".tif"), updated[..., i], metadata=None, photometric="minisblack"
        )
    dump(out / "meta.json", geometry)
    recovered, _ = read_mesh(out)
    if array_hash(recovered) != details["output_xyz_sha256"]:
        raise RuntimeError("Output failed the coordinate round-trip")
    tifffile.imwrite(
        target / "changed.tif", edits.astype("u1") * 255, metadata=None, photometric="minisblack"
    )
    dump(target / "report.json", details)
    preview.save(target / "sections.png")
    return details
