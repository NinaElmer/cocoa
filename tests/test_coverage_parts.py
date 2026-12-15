import numpy as np
from scipy.stats import norm

from cocoa import coverage


def test_pit_single_member_is_gaussian_cdf():
    rng = np.random.default_rng(0)
    mu, s2, y = (
        rng.normal(size=(100, 1)),
        np.exp(rng.normal(size=(100, 1))),
        rng.normal(size=100),
    )
    np.testing.assert_allclose(
        coverage.pit_values(mu, s2, y), norm.cdf(y, mu[:, 0], np.sqrt(s2[:, 0]))
    )


def test_pit_is_uniform_for_calibrated_mixture():
    rng = np.random.default_rng(1)
    n, m = 200000, 4
    mu = rng.normal(size=(n, m))
    s2 = np.full((n, m), 0.25)
    pick = rng.integers(m, size=n)
    y = mu[np.arange(n), pick] + 0.5 * rng.normal(size=n)
    cov = coverage.coverage_from_pit(coverage.pit_values(mu, s2, y), (0.683, 0.954))
    np.testing.assert_allclose(cov, (0.683, 0.954), atol=0.005)


def test_membership_matrix_sums_weighted_events():
    sets = [np.array([0, 2]), np.array([1]), np.array([0, 1, 2, 3])]
    w = np.array([1.0, 2.0, 3.0, 4.0])
    m = coverage.membership(sets, 4, w)
    np.testing.assert_allclose(m @ np.ones(4), [4.0, 2.0, 10.0])


def test_histogram_sets_partition_events():
    rng = np.random.default_rng(2)
    obs = {"a": rng.normal(size=1000), "b": rng.exponential(size=1000)}
    sets, meta = coverage.histogram_sets(obs, n_bins=10)
    assert len(sets) == len(meta) == 20
    for k in range(2):
        idx = np.sort(np.concatenate(sets[10 * k : 10 * (k + 1)]))
        np.testing.assert_array_equal(idx, np.arange(1000))


def test_interval_coverage():
    samples = np.random.default_rng(3).normal(size=(4000, 3))
    truth = np.array([0.0, 1.5, 3.0])
    cov = coverage.interval_coverage(samples, truth, (0.683, 0.954))
    np.testing.assert_array_equal(cov, [[True, False, False], [True, True, False]])


def test_observables_on_back_to_back_photons():
    p = np.zeros((1, 5, 4))
    p[0, 2] = [50.0, 30.0, 40.0, 0.0]
    p[0, 3] = [50.0, -30.0, -40.0, 0.0]
    p[0, 4] = [20.0, 0.0, 20.0, 0.0]
    obs = list(coverage.observables(p).values())
    np.testing.assert_allclose([o[0] for o in obs], [50.0, 50.0, 100.0, 20.0])


def test_student_t_pit_and_nll():
    from scipy.stats import t as student

    rng = np.random.default_rng(4)
    n = 200000
    nu = rng.uniform(2.5, 8.0, size=(n, 1))
    s2 = np.exp(rng.normal(size=(n, 1)))
    mu = rng.normal(size=(n, 1))
    y = mu[:, 0] + np.sqrt(s2[:, 0]) * rng.standard_t(nu[:, 0])
    pit = coverage.pit_values(mu, s2, y, nu)
    np.testing.assert_allclose(
        coverage.coverage_from_pit(pit, (0.683, 0.954)), (0.683, 0.954), atol=0.005
    )
    expected = -np.mean(student.logpdf(y, nu[:, 0], mu[:, 0], np.sqrt(s2[:, 0])))
    np.testing.assert_allclose(
        coverage.mixture_nll(mu, s2, y, nu), expected, rtol=1e-10
    )


def test_neighbour_sets_are_disjoint_and_local():
    rng = np.random.default_rng(0)
    coords = rng.normal(size=(4000, 13))
    sets, sizes, n_xi = coverage.neighbour_sets(coords, rng)
    assert n_xi is None
    for n in coverage.NEIGHBOUR_SIZES:
        chosen = [s for s, m in zip(sets, sizes) if m == n]
        assert len(chosen) == min(
            coverage.N_SUBSETS, int(coverage.NEIGHBOUR_FRACTION * 4000) // n
        )
        assert all(len(s) == n for s in chosen)
        flat = np.concatenate(chosen)
        assert len(np.unique(flat)) == len(flat)  # disjoint within one size
    # a neighbourhood is more compact than a random set of the same size
    u = (coords - coords.mean(0)) / coords.std(0)
    s = sets[0]
    random = rng.choice(len(u), len(s), replace=False)
    assert u[s].std(0).mean() < u[random].std(0).mean()
