"""Short-range kernel: coordinates, fit, random Fourier features, stage 6, predictive and replicas."""

import os

import numpy as np
import pytest
import torch

from cocoa import coverage, io
from cocoa.kernel import (
    FourierFeatures,
    Kernel,
    fit_lengths,
    fit_metric,
    neighbour_pairs,
    pair_terms,
    physical_coordinates,
    replica_draws,
    variance_growth,
)
from cocoa.kernel_check import azimuth, boost_z, energy_share, rotate_final_state
from cocoa.model import Replicas, load_predictive
from cocoa.run import run as main
from conftest import run_args as args


def massless_events(n, rng):
    """g g -> 3 massless particles with momentum conservation, partonic frame boosted along z."""
    e = rng.uniform(50.0, 300.0, n)
    p = np.zeros((n, 5, 4))
    p[:, 0] = np.column_stack([e, 0 * e, 0 * e, e])
    p[:, 1] = np.column_stack([e, 0 * e, 0 * e, -e])
    # three momenta in a plane with energy fractions x1, x2, then rotated at random
    x1, x2 = rng.uniform(0.6, 0.95, n), rng.uniform(0.6, 0.95, n)
    x3 = 2 - x1 - x2
    ok = (x3 > 0.1) & (x3 < 0.95)
    cos12 = 1 - 2 * (1 - x3) / (x1 * x2)
    ok &= np.abs(cos12) < 1
    p, e, x1, x2, cos12 = p[ok], e[ok], x1[ok], x2[ok], cos12[ok]
    q1 = (x1 * e)[:, None] * np.column_stack([np.ones_like(e), 0 * e, 0 * e])
    q2 = (x2 * e)[:, None] * np.column_stack([cos12, np.sqrt(1 - cos12**2), 0 * e])
    q3 = -(q1 + q2)
    for k, q in enumerate((q1, q2, q3)):
        p[:, 2 + k, 0], p[:, 2 + k, 1:] = np.linalg.norm(q, axis=1), q
    p = rotate_final_state(p, rng.uniform(0, np.pi, len(p)), rng)
    return boost_z(p, np.tanh(rng.uniform(-1, 1, len(p))))


def test_physical_coordinates_under_symmetries():
    rng = np.random.default_rng(0)
    p = massless_events(500, rng)
    u = physical_coordinates(p)
    assert u.shape == (len(p), 13) and np.all(np.isfinite(u))
    # a rotation about the beam keeps everything but the azimuth
    turned = physical_coordinates(azimuth(p, 1.3, rng))
    np.testing.assert_allclose(turned[:, :11], u[:, :11], atol=1e-9)
    dphi = np.angle((turned[:, 11] + 1j * turned[:, 12]) / (u[:, 11] + 1j * u[:, 12]))
    np.testing.assert_allclose(np.abs(dphi), 1.3, atol=1e-9)
    # a common scale moves only log s_hat, a boost only the rapidity
    shifted = physical_coordinates(p * 1.5)
    np.testing.assert_allclose(shifted[:, :9], u[:, :9], atol=1e-9)
    np.testing.assert_allclose(shifted[:, 10:], u[:, 10:], atol=1e-9)
    np.testing.assert_allclose(shifted[:, 9] - u[:, 9], 2 * np.log(1.5), atol=1e-9)
    boosted = physical_coordinates(boost_z(p, np.full(len(p), np.tanh(0.4))))
    np.testing.assert_allclose(boosted[:, :10], u[:, :10], atol=1e-8)
    np.testing.assert_allclose(boosted[:, 11:], u[:, 11:], atol=1e-8)
    np.testing.assert_allclose(boosted[:, 10] - u[:, 10], -0.4, atol=1e-9)
    # a change of the energy sharing keeps the event massless and momentum conserving
    moved, ok = energy_share(p, 0.05, rng)
    m2 = moved[ok, 2:, 0] ** 2 - (moved[ok, 2:, 1:] ** 2).sum(-1)
    np.testing.assert_allclose(m2 / moved[ok, 2:, 0] ** 2, 0, atol=1e-9)
    np.testing.assert_allclose(moved[ok, :2].sum(1), moved[ok, 2:].sum(1), atol=1e-8)


def test_pair_likelihood_recovers_lengths():
    rng = np.random.default_rng(1)
    true = np.array([0.4, 1.0, 2.5])
    u = rng.uniform(0, 6, (3000, 3))
    c = Kernel.corr(u[:, None] / true, u[None] / true)
    g = np.linalg.cholesky(c + 1e-8 * np.eye(len(u))) @ rng.standard_normal(len(u))
    pairs = neighbour_pairs(u, 16, None, rng)
    lengths, nll, none = fit_lengths(
        u, pairs, pair_terms(*pairs, g, np.ones(len(u))), steps=400
    )
    assert nll < none
    np.testing.assert_allclose(lengths, true, rtol=0.2)


def test_full_metric_finds_a_rotated_kernel():
    rng = np.random.default_rng(4)
    rot = np.array([[np.cos(0.6), -np.sin(0.6)], [np.sin(0.6), np.cos(0.6)]])
    true = np.diag([1 / 0.3, 1 / 1.5]) @ rot.T  # short along one diagonal direction
    u = rng.uniform(0, 4, (3000, 2))
    v = u @ true.T
    g = np.linalg.cholesky(
        Kernel.corr(v[:, None], v[None]) + 1e-8 * np.eye(len(u))
    ) @ rng.standard_normal(len(u))
    pairs = neighbour_pairs(u, 16, None, rng)
    terms = pair_terms(*pairs, g, np.ones(len(u)))
    L_diag, nll_diag, _ = fit_metric(u, pairs, terms, full=False, steps=300)
    L_full, nll_full, _ = fit_metric(u, pairs, terms, full=True, steps=300)
    assert nll_full < nll_diag
    np.testing.assert_allclose(L_full.T @ L_full, true.T @ true, rtol=0.25, atol=0.5)
    kern = Kernel(L_full, np.zeros(2), np.ones(2))
    np.testing.assert_allclose(kern.lengths, 1 / np.sqrt(np.diag(L_full.T @ L_full)))


def test_pair_terms_with_a_low_rank_part():
    fac = np.array([[0.3, 0.4], [0.0, 0.5]])
    i, j = np.array([0]), np.array([1])
    ti, tj, a, b = pair_terms(i, j, np.array([1.0, -1.0]), np.array([1.0, 0.5]), fac)
    np.testing.assert_allclose(a, 0.2 / np.sqrt(0.5))
    np.testing.assert_allclose(b, np.sqrt(0.75 * 0.25) / np.sqrt(0.5))
    np.testing.assert_allclose([ti[0], tj[0]], [1.0, -1.0 / np.sqrt(0.5)])


def test_fourier_features_reproduce_the_kernel():
    rng = np.random.default_rng(2)
    u = rng.normal(0, 1.0, (200, 4))
    ff = FourierFeatures(4, 20000, 7)
    phi = ff(u)
    np.testing.assert_allclose((phi**2).sum(1), 1.0, atol=1e-12)
    assert np.abs(phi @ phi.T - Kernel.corr(u[:, None], u[None])).max() < 0.04
    # the same features in chunks
    w = rng.standard_normal((ff.n, 3))
    np.testing.assert_allclose(ff.noise(u, w, chunk=17), phi @ w)


def test_variance_growth_of_identical_points():
    u = np.zeros((10, 2))
    assert variance_growth(
        u, np.ones(10), 10, np.random.default_rng(0)
    ) == pytest.approx(9.0)
    far = np.arange(10.0)[:, None] * np.array([[100.0, 0.0]])
    assert variance_growth(
        far, np.ones(10), 10, np.random.default_rng(0)
    ) == pytest.approx(0.0, abs=1e-12)


def test_replicas_do_not_depend_on_the_others():
    w1, z1 = replica_draws(3, [4, 9], 50, 2)
    w2, z2 = replica_draws(3, [9, 4, 1], 50, 2)
    np.testing.assert_array_equal(w1, w2[:, [1, 0]])
    np.testing.assert_array_equal(z1, z2[[1, 0]])


@pytest.fixture(autouse=True)
def float32_default():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(previous)


def test_kernel_stage_predictive_and_replicas(data_file, tmp_path):
    run_dir = main(
        args(
            data_file,
            tmp_path,
            "stages=[1,2,3,4,5,6]",
            "kernel.steps=50",
            "kernel.features=500",
        )
    )
    assert io.stage_done(run_dir, 6) and io.latest_stage(run_dir) == 6
    kern = Kernel.load(run_dir)
    assert kern.base_stage == 5 and kern.dim == 13 and np.all(kern.lengths > 0)
    np.testing.assert_array_equal(
        io.load_stage(run_dir, 6, "test")["mu"], io.load_stage(run_dir, 5, "test")["mu"]
    )
    assert os.path.exists(os.path.join(run_dir, "stage6", "kernel.csv"))

    # the predictive at new points reproduces every stage at the test points
    momenta = io.load_run(run_dir, 1)["momenta"]
    for stage in range(1, 6):
        saved = io.load_run(run_dir, stage)
        pred = load_predictive(run_dir, stage)(momenta)
        np.testing.assert_allclose(pred["mu"], saved["mu"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.exp(pred["logs2"]), saved["sigma2"], rtol=1e-5)
        if saved["factor"] is None:
            assert pred["factor"] is None
        else:
            np.testing.assert_allclose(
                pred["factor"], saved["factor"], rtol=1e-4, atol=1e-6
            )

    # a replica is the same function on any set of points
    reps = Replicas(run_dir, seed=5)
    full = reps.standardised(momenta[:40], [0, 1, 2])
    np.testing.assert_allclose(
        reps.standardised(momenta[10:20], [2, 0])[:, [1, 0]],
        full[10:20, [0, 2]],
        rtol=1e-10,
    )
    assert not np.allclose(full[:, 0], full[:, 1])

    run = io.load_run(run_dir, 6)
    assert run["kernel"] is not None
    res, _ = coverage.evaluate(run, 50, np.random.default_rng(0))
    assert {"kernel", "full", "diagonal"} <= set(res["observables"]["relative"])


def test_kernel_stage_on_a_heteroscedastic_surrogate(data_file, tmp_path):
    run_dir = main(
        args(data_file, tmp_path, "predictor.rank=0", "stages=[1,6]", "kernel.steps=20")
    )
    assert Kernel.load(run_dir).base_stage == 1
    out = io.load_stage(run_dir, 6, "train")
    assert out["mu"].ndim == 1 and "factor" not in out
    reps = Replicas(run_dir)
    y = reps.standardised(io.load_run(run_dir, 6)["momenta"][:5], range(200))
    pred = load_predictive(run_dir, 6)(io.load_run(run_dir, 6)["momenta"][:5])
    np.testing.assert_allclose(
        y.mean(1),
        pred["mu"][:, 0],
        atol=4 * np.sqrt(np.exp(pred["logs2"][:, 0]) / 200).max(),
    )
