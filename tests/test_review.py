import base64
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from research.example import sample
from sheetpatch.review import plane_lines, render_payload, write_review


def test_iso_z():
    y, x = np.mgrid[:5, :6]
    mesh = np.stack([x, y, 3 * x + y], axis=-1).astype("f")
    for height in (0.1, 3, 8.7):
        pts = plane_lines(mesh, height)
        assert pts.shape[0] > 0
        assert np.allclose(3 * pts[..., 0] + pts[..., 1], height)
    assert plane_lines(mesh, 100).size == 0


def read(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as f:
        return np.array(f)


@pytest.mark.parametrize("axis", range(3))
def test_sprite_axes_and_extent(axis):
    xyz, mask, v, o = sample()
    p = render_payload("sample", {"Chart": xyz, "Copy": xyz}, mask, 1, v, o, "test", axis=axis)
    dims = "XYZ"
    assert p["axes"][2] == dims[axis]
    a = read(p["scan"])
    assert len(a) % len(p["levels"]) == 0
    assert p["planes"][0] == p["planes"][1]
    assert sum(map(len, p["planes"][0])) > 0
    h = len(a) // len(p["levels"])
    assert read(p["surfaces"][1]).shape == (7 * 121, 121)
    assert read(p["mask"]).shape == (121, 121)
    ix, iy, iz = [dims.index(c) for c in p["axes"]]
    levels = np.percentile(v[::2, ::2, ::2], [5, 99])
    for k, z in enumerate(p["levels"]):
        q = o.copy()
        q[ix] = p["x0"] + 5
        q[iy] = p["y0"] + 4
        q[iz] = z
        b = v[tuple((q - o)[::-1])]
        expected = int(np.clip((b - levels[0]) * 255 / (levels[1] - levels[0]), 0, 255))
        assert abs(int(a[k * h + 4, 5]) - expected) <= 1


def test_anchor_guard():
    xyz, mask, v, o = sample()
    copy = xyz.copy()
    copy[0, 0, 0] += 3.0
    with pytest.raises(ValueError, match="known point"):
        render_payload("sample", {"Chart": xyz, "Changed": copy}, mask, 1, v, o, "test")


def test_local_only(tmp_path: Path):
    dest = tmp_path / "test.html"
    write_review(dest, {"label": "Panel < A & B"})
    text = dest.read_text()
    assert "Panel < A" not in text
    assert "default-src" in text
    assert text.count("<script>") == 1 and "__SHEET_DATA__" not in text
    assert "fetch(" not in text and "http:" not in text and "https:" not in text
    with pytest.raises(FileExistsError):
        write_review(dest, {})
