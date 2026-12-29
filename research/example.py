"""Make a tiny rippled-surface example requiring no external data."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile


def sample():
    # Deliberately offset X/Y/Z to make swapped axes or an ignored crop origin visible.
    origin = np.array([173, 584, 270])

    def height(x, y):
        u, v = (x - 49) / 14.0, (y - 46) / 16.0
        return 26 + 1.1 * np.sin(0.09 * x + 0.025 * y) + 1.55 * np.exp(-(u * u + v * v))

    y, x = np.mgrid[6:88:2, 10:92:2]
    xyz = (np.stack([x, y, height(x, y)], axis=-1) + origin).astype("f")
    z, y, x = np.ogrid[:53, :95, :103]
    rng = np.random.default_rng(16)
    t = z - height(x, y)
    v = 32 + 125 * np.exp(-0.5 * (t / 1.36) ** 2) + 80 * np.exp(-0.5 * ((t + 9.2) / 1.1) ** 2)
    v += rng.normal(0.0, 3.0, size=v.shape)
    v = np.clip(v, 0, 255).astype(np.uint8)
    empty = (np.arange(41)[:, None] - 20) ** 2 + (np.arange(41) - 20) ** 2 <= 7**2
    return xyz, empty, v, origin


def write_example(root):
    a, mask, ct, origin = sample()
    a[mask] = -1
    mesh = Path(root) / "example.tifxyz"
    mesh.mkdir(parents=True, exist_ok=False)
    for i, name in enumerate("xyz"):
        tifffile.imwrite(mesh / (name + ".tif"), a[..., i], metadata=None)
    (mesh / "meta.json").write_text(
        json.dumps({"format": "tifxyz", "type": "seg", "scale": [0.5, 0.5]})
    )
    np.savez(Path(root) / "example.npz", ct=ct, origin=origin)
    return mesh


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    dest = cli.parse_args().out
    if dest.exists():
        cli.error("Choose a new directory")
    write_example(dest)
