import numpy as np
import pytest

from rapidw import (
    OGW_DAMAGES,
    Grid,
    SensorNetwork,
    damage_map,
    e_rapid,
    elliptical_distributions,
    localize,
    rapid,
    rapid_w,
    weighting_function,
)
from rapidw.core import gaussian_blur
from rapidw.synthetic import random_sdc, synthetic_sdc

from reference_loops import calculate_rapid_main


@pytest.mark.parametrize("beta", [1.009, 1.02, 1.05])
def test_matches_loop_implementation(beta):
    sdc = np.random.default_rng(1).uniform(0, 0.2, size=(6, 6))
    n_ref, nw_ref = calculate_rapid_main(sdc, beta)
    dist = elliptical_distributions(beta=beta)
    np.testing.assert_allclose(rapid(sdc, dist), n_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(weighting_function(dist, 1.0), nw_ref, rtol=1e-12)
    np.testing.assert_allclose(rapid_w(sdc, dist, 1.0), n_ref / nw_ref, rtol=1e-12)


def test_distribution_properties():
    dist = elliptical_distributions(beta=1.05)
    assert dist.shape == (36, 50, 50)
    assert dist.min() >= 0 and dist.max() <= 1
    # a grid point on the direct path T1(45,47)-T7(45,3) gets E = 1
    assert dist[0, 45, 20] == pytest.approx(1.0)
    # far away from path T1-T7 the distribution vanishes
    assert dist[0, 5, 20] == 0


def test_beta_must_exceed_one():
    with pytest.raises(ValueError):
        elliptical_distributions(beta=1.0)


def test_batch_and_matrix_sdc_shapes():
    dist = elliptical_distributions()
    batch = np.random.default_rng(0).uniform(size=(4, 36))
    out = rapid_w(batch, dist)
    assert out.shape == (4, 50, 50)
    np.testing.assert_allclose(out[2], rapid_w(batch[2], dist))
    np.testing.assert_allclose(rapid(batch[0].reshape(6, 6), dist), rapid(batch[0], dist))
    with pytest.raises(ValueError):
        rapid(np.ones(35), dist)
    with pytest.raises(ValueError):
        rapid(np.full(36, np.nan), dist)


def test_rapid_w_is_bounded_by_sdc_range():
    """P_W is a weighted mean of the SDCs (with c>=0 pulling toward 0)."""
    dist = elliptical_distributions(beta=1.05)
    sdc = np.random.default_rng(2).uniform(0.2, 0.9, 36)
    pw = rapid_w(sdc, dist, c=0.0)
    covered = dist.sum(axis=0) > 0
    assert pw[covered].min() >= sdc.min() - 1e-12
    assert pw[covered].max() <= sdc.max() + 1e-12
    assert np.all(pw[~covered] == 0)


def test_constant_sdc_removes_geometry_bias():
    """With equal SDCs, RAPID peaks where ellipses overlap; RAPID-W (c=0) is flat."""
    dist = elliptical_distributions(beta=1.05)
    sdc = np.full(36, 0.3)
    p = rapid(sdc, dist)
    assert p.max() > 2 * np.median(p[p > 0])
    pw = rapid_w(sdc, dist, c=0.0)
    covered = dist.sum(axis=0) > 0
    np.testing.assert_allclose(pw[covered], 0.3)


def test_rapid_w_reduces_beta_dependency():
    """Paper Fig. 3: P and W grow with beta, P_W stays nearly constant."""
    sdc = random_sdc(rng=3)
    pts = [(8, 8), (16, 16), (25, 25)]
    vals = {}
    for beta in (1.01, 1.1):
        dist = elliptical_distributions(beta=beta)
        p, w = rapid(sdc, dist), weighting_function(dist)
        vals[beta] = np.array([[p[i, j], w[i, j], p[i, j] / w[i, j]] for i, j in pts])
    ratio = vals[1.1] / vals[1.01]
    assert np.all(ratio[:, 0] > 1.5) and np.all(ratio[:, 1] > 1.5)  # P, W grow with beta
    assert np.all(np.abs(ratio[:, 2] - 1) < 0.25)  # P_W nearly flat


def test_rapid_w_localizes_synthetic_damage_better():
    dist = elliptical_distributions(beta=1.02)
    err = {"RAPID": [], "RAPID-W": []}
    for k, xy in enumerate(OGW_DAMAGES):
        sdc = synthetic_sdc(xy, noise=0.02, rng=k)
        for m in err:
            err[m].append(np.hypot(*(localize(damage_map(sdc, m, distributions=dist)) - xy)))
    assert np.mean(err["RAPID-W"]) < np.mean(err["RAPID"])


def test_e_rapid_average_and_blur():
    dist = elliptical_distributions(beta=1.05)
    sdc = np.full(36, 0.5)
    out = e_rapid(sdc, dist)
    covered = (dist > 0).sum(axis=0) > 0
    assert out.max() <= 0.5 + 1e-12 and np.all(out[~covered] == 0)
    blurred = e_rapid(sdc, dist, blur_sigma=1.5)
    assert blurred.shape == out.shape
    assert blurred.sum() == pytest.approx(out.sum(), rel=0.05)


def test_gaussian_blur_preserves_constant():
    img = np.full((10, 12), 2.0)
    np.testing.assert_allclose(gaussian_blur(img, 2.0), img)


def test_localize_and_custom_grid():
    grid = Grid(nx=11, ny=6, spacing=5.0, origin=(0.0, 0.0))
    score = np.zeros(grid.shape)
    score[3, 4] = 1
    np.testing.assert_allclose(localize(score, grid), [15.0, 20.0])
    batch = np.stack([score, np.roll(score, 1, axis=0)])
    np.testing.assert_allclose(localize(batch, grid), [[15, 20], [20, 20]])


def test_custom_network():
    net = SensorNetwork(transducers=np.array([[0, 0], [10, 0], [0, 10], [10, 10]]), pairs=((1, 4), (2, 3)))
    dist = elliptical_distributions(net, Grid(11, 11), beta=1.05)
    assert dist.shape == (2, 11, 11)
    assert localize(rapid_w(np.array([1.0, 1.0]), dist, c=1.0), Grid(11, 11)).tolist() == [5.0, 5.0]
    with pytest.raises(ValueError):
        SensorNetwork(transducers=np.zeros((2, 2)), pairs=((1, 2),))


def test_unknown_method():
    with pytest.raises(ValueError):
        damage_map(np.ones(36), "RAPID-X")
