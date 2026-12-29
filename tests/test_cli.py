import json

import numpy as np
import pytest
import tifffile

from research.example import sample, write_example
from sheetpatch.__main__ import run
from sheetpatch.engine import propose, select
from sheetpatch.portable import NumpyModel
from sheetpatch.storage import array_hash, read_mesh, read_scan


def arguments(mesh, scan, dest):
    return ["propose", str(mesh), "--scan", str(scan), "--at", "20", "20", "--out", str(dest)]


@pytest.mark.parametrize("learned", [False, True])
def test_round_trip(tmp_path, learned):
    mesh = write_example(tmp_path)
    a, _ = read_mesh(mesh)
    original = {f.name: f.read_bytes() for f in mesh.iterdir()}
    assert run(["inspect", str(mesh)])["interior_components"][0]["count"] == 149
    scan = tmp_path / "example.npz"
    out = tmp_path / "out"
    args = arguments(mesh, scan, out)
    if not learned:
        args += ["--slope-only"]
    detail = run(args)
    assert original == {f.name: f.read_bytes() for f in mesh.iterdir()}
    assert detail == json.loads((out / "report.json").read_text())
    assert not detail["preview_only"] and detail["review_required"]
    assert detail["input_xyz_sha256"] == array_hash(a)
    assert detail["orientation_reversals_vs_plate"] == 0
    assert detail["method"] == ("learned" if learned else "slope")
    assert (out / "sections.png").stat().st_size > 1000
    g, m, _, _ = sample()
    final, meta = read_mesh(out / "proposal.tifxyz")
    assert meta["scale"] == [0.5, 0.5]
    assert array_hash(final) == detail["output_xyz_sha256"]
    np.testing.assert_array_equal(tifffile.imread(out / "changed.tif"), 255 * m)
    np.testing.assert_array_equal(g[~m], final[~m])
    assert np.mean(np.abs(g[m, -1] - final[m, -1])) < 0.6
    with pytest.raises(FileExistsError):
        run(args)
    with pytest.raises(ValueError, match="destination"):
        run(arguments(mesh, scan, mesh / "new"))


def test_weak_signal_has_preview_but_no_export(tmp_path):
    mesh = write_example(tmp_path)
    _, _, v, o = sample()
    v.fill(112)
    path = tmp_path / "flat.npz"
    np.savez(path, ct=v, origin=o)
    dest = tmp_path / "result"
    r = run(arguments(mesh, path, dest) + ["--slope-only"])
    assert r["warnings"] and r["preview_only"]
    assert "output_xyz_sha256" not in r
    assert {f.name for f in dest.iterdir()} == {"report.json", "sections.png"}


def test_bad_crop_refused(tmp_path):
    a, m, v, o = sample()
    a[m] = -1
    s = select(a, (20, 20))
    with pytest.raises(ValueError, match="margin"):
        propose(s, v[:5], o)
    scan = tmp_path / "bad.npz"
    np.savez(scan, ct=v, origin=o[:2])
    with pytest.raises(ValueError, match="origin"):
        read_scan(scan, s)
    with pytest.raises(ValueError, match="margin"):
        propose(s, v, o[::-1])


def test_registered_array_and_crop_agree(tmp_path):
    a, m, v, o = sample()
    a[m] = -1
    a[~m] -= o
    s = select(a, (20, 20))
    scan = tmp_path / "volume.npy"
    np.save(scan, v)
    part, offset = read_scan(scan, s)
    r = propose(s, part, offset)
    b = propose(s, v, np.zeros(3))
    np.testing.assert_allclose(r.candidate, b.candidate, atol=1.0e-4)


def test_invalid_meta_plane_and_checkpoint(tmp_path):
    mesh = write_example(tmp_path)
    meta = mesh / "meta.json"
    original = meta.read_bytes()
    meta.write_text('{"scale":[1,-1]}')
    with pytest.raises(ValueError, match="scale"):
        read_mesh(mesh)
    meta.write_bytes(original)
    tifffile.imwrite(mesh / "y.tif", np.ones((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        read_mesh(mesh)
    bad = tmp_path / "bad.npz"
    np.savez(bad, bogus=np.ones(3))
    with pytest.raises((ValueError, KeyError)):
        NumpyModel(bad)
