import numpy as np
import pytest

from research.example import sample
from sheetpatch import engine
from sheetpatch.coarse import expand
from sheetpatch.geometry import chart, reverse
from sheetpatch.mesh import grid, initialize, normals, profiles


def planar():
    y, x = np.indices((45, 49), dtype=np.float32)
    z = 180 + 0.13 * x - 0.24 * y
    p = np.stack((2 * x + 20.0, 2 * y + 19.0, z), axis=-1)
    m = (x - 24) ** 2 + (y - 22) ** 2 <= 6**2
    return p, m


def test_differential_operators():
    g = grid((3, 4)).toarray()
    assert g.shape == (12, 12)
    assert np.array_equal(g, g.T)
    assert np.array_equal(np.nonzero(g[5])[0], [1, 4, 5, 6, 9])
    assert g[5, 5] == 4 and sum(g[5]) == 0


@pytest.mark.parametrize("degree", [1, 2])
def test_interpolant_affine_and_anchor_exactness(degree):
    p, m = planar()
    a = p.copy()
    a[m] = np.nan
    v = initialize(a, m, degree)
    assert np.array_equal(v[~m], p[~m])
    np.testing.assert_allclose(v, p, rtol=0.0, atol=5e-5)
    a[m] = 100000.0
    np.testing.assert_array_equal(initialize(a, m, degree), v)


def test_sample_zyx():
    z, y, x = np.mgrid[:8, :5, :7]
    v = z * 100 + y * 10 + x
    profiles_xyz = profiles(
        v.astype("f"),
        [70, 35, 130],
        np.array([[73.5, 37.0, 132.5]]),
        np.array([[0.0, 0.0, 1.0]]),
        [-1, 0, 1],
    )
    np.testing.assert_allclose(profiles_xyz, [[173.5, 273.5, 373.5]])


def test_reversing_the_chart_is_an_involution():
    a = np.random.default_rng(111).normal(size=(17, 19, 32))
    r = reverse(a)
    np.testing.assert_allclose(r[..., 0], a[..., 24])
    np.testing.assert_allclose(r[..., 29:], -a[..., 29:])
    np.testing.assert_allclose(reverse(r), a)


def test_observed_data_only():
    p, m, v, o = sample()
    a = p.copy()
    a[m] = np.nan
    c1 = chart(a, m, v, o)
    a[m] = np.array([1000, 1200, 180])
    c2 = chart(a, m, v, o)
    np.testing.assert_array_equal(c1.features, c2.features)
    np.testing.assert_array_equal(c1.plate, c2.plate)
    assert np.isfinite(c1.features).all()
    assert np.isfinite(normals(c1.plate)).all()


def test_gaps_use_eight_connectivity():
    a, _ = planar()
    a[10, 21, 2] = -1
    a[11, 22, :] = np.nan
    a[0:3, 11] = -1
    a[9, 0] = np.nan
    assert list(engine.gaps(a)) == [{"row": 10, "column": 21, "count": 2, "shape": [2, 2]}]
    with pytest.raises(ValueError, match="extrapolation"):
        engine.select(a, (2, 11))


def test_fail_closed_on_wrong_anchor_and_colliding_gaps():
    p, m = planar()
    p[m] = -1
    with pytest.raises(ValueError, match="already valid"):
        engine.select(p, (4, 21))
    with pytest.raises(ValueError, match="outside"):
        engine.select(p, (-1, 0))
    p[12, 24] = -1
    with pytest.raises(ValueError, match="Another missing"):
        engine.select(p, (22, 24))
    with pytest.raises(ValueError, match="spacing"):
        engine.select(p * 20, (22, 24))


def test_coarse_grid():
    y, x = np.indices((9, 9), dtype=np.float32)
    base = np.stack([20 * x + 10, 20 * y + 20, x * 0.3 + y * 0.1 + 55], -1)
    a = base.copy()
    a[3:6, 3:6] = -1
    s = engine.select(a, (5, 4))
    assert s.stride == 10
    dense, holes, *_ = expand(s.xyz, s.missing, s.stride)
    assert holes.shape == (81, 81)
    assert np.array_equal(holes[::10, ::10], s.missing)
    np.testing.assert_allclose(dense[::10, ::10][~s.missing], base[~s.missing], rtol=1.0e-5)
    assert np.isfinite(dense[~holes]).all()


def test_an_inversion_and_a_displaced_anchor_are_refused():
    p, m = planar()
    shift = np.zeros(m.shape)
    steps = engine.spacing(p)
    engine.check_result(p.copy(), p, m, steps, shift)
    bad = p.copy()
    bad[22, 24] = p[22, 26]
    with pytest.raises(ValueError, match="flipped|Fold"):
        engine.check_result(bad, p, m, steps, shift)
    bad = p.copy()
    bad[1, 2] += 1
    with pytest.raises(ValueError, match="Anchor"):
        engine.check_result(bad, p, m, steps, shift)
