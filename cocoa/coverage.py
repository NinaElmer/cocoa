"""
Coverage of surrogate uncertainties in amplitude space and in observable space.

Usage:
    cocoa-coverage results/<run_dir> [more runs ...] [--stage N] [--n_rep 1000] [--seed 0]
                   [--features M]

Reads the test-split predictive model of a cocoa-run directory, by default of its last
finished stage, and writes coverage_stage<N>.json and plots into the run directory.
Several runs are pooled as independent trainings.

Amplitude space:
    The predictive distribution of each event is the equal-weight mixture over the
    M members (ensemble members or posterior draws) of N(mu_m, sigma2_m) in the
    transformed space y = (log A - a) / b. Its CDF evaluated at the true y gives a
    PIT value per event, from which the coverage at any nominal level follows.

Observable space:
    Replica r picks member m = r mod M and draws
        y_i = mu_im + sum_a F_ima z_a + sqrt(sigma2_im - sum_a F_ima^2) eps_i
    with z ~ N(0, 1) shared by all events of the replica and eps_i independent.
    Every observable is a fixed linear functional T = sum_i c_i A_i over test
    events (histogram bins and random event subsets), so each replica gives one
    value of T, and the replica quantiles give its interval.
    For each size n the subsets are disjoint, min(N_SUBSETS, n_events // n) sums
    over a random partition of the test events, so that their coverage indicators
    are independent given the trained model. For a calibrated model the observed
    coverage of m sums then scatters about the nominal level l by the binomial
    sqrt(l (1 - l) / m). The counts are stored as subset_counts and n_hist_bins.
    The bins of one observable are disjoint, those of different observables share
    events, so the bins count as the N_BINS of one observable.
    Nearest-neighbour sums test the short-range correlations. For each size n in
    NEIGHBOUR_SIZES, random anchor events and the n events closest to each, by
    Euclidean distance in the kernel coordinates scaled by the fitted lengths (without a
    kernel, the standardised coordinates), form disjoint sums of
    events not used by earlier anchors, at most N_SUBSETS of them and at most
    NEIGHBOUR_FRACTION of the events per size, so that the neighbourhoods stay local.
    Random subsets and bins are dominated by isolated events, a neighbourhood has many
    events within a correlation length. With a stage-6 kernel, neighbour_n_xi stores the
    median over the sums of the mean of n_xi = sum_{j != i} K_ij within a sum.
    The variants:
        full       members + correlated aleatoric part (F from the run)
        diagonal   members + independent aleatoric part with the same marginal
        epistemic  members only, for an ensemble of several networks
        kernel     as full, with eps_i replaced by a smooth random function g(x_i)
                   with the short-range kernel of stage 6 (only for stage 6)
    and two choices of event weights c_i:
        flat       c_i = 1, the bin sum of amplitudes, which emphasises large
                   amplitudes on an unweighted sample
        relative   c_i = 1 / A_ref,i with A_ref = exp(y_std mean_m mu_im + y_mean), the
                   median A_0 of the paper, so T measures relative deviations (cross
                   section for a sample unweighted against the surrogate). The weights
                   must not depend on the truth, otherwise even a calibrated model is
                   biased in large sums by E[exp(mu - y_true)] = exp(sigma2 / 2).
"""

import argparse
import contextlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from scipy.special import gammaln, ndtr, ndtri, stdtr  # noqa: E402

from cocoa.kernel import FourierFeatures, physical_coordinates  # noqa: E402

LEVELS = (0.683, 0.954)
SUBSET_SIZES = (1, 10, 100, 1000, 10000)
N_SUBSETS = 300
N_BINS = 20
NEIGHBOUR_SIZES = (10, 100, 1000)
NEIGHBOUR_FRACTION = 0.5
NEIGHBOUR_SEED = 0  # own generator, so that the subsets and replicas are the same as without neighbour sums


# ---------------------------------------------------------------- loading


def load_run(run_dir, stage=None):
    """Test-split predictive model of a run. Runs of cocoa-run are read per stage (default:
    the last finished stage), older runs from their flat file layout."""
    if os.path.exists(os.path.join(run_dir, "preprocessing.npz")):
        from cocoa import io

        return io.load_run(run_dir, stage)
    return load_legacy_run(run_dir)


def load_legacy_run(run_dir):
    def ld(name):
        return np.load(os.path.join(run_dir, name + ".npy"))

    mu = ld("pred_all_raw_test").astype(np.float64)
    sigma2 = ld("sigma2s_all_raw_test").astype(np.float64)
    y_true = ld("amps_raw_test").astype(np.float64).reshape(-1)
    momenta = ld("momenta_test")
    mean, std = ld("means")[-1], ld("stds")[-1]
    if mu.ndim == 1:
        mu, sigma2 = mu[:, None], sigma2[:, None]
    factor_path = os.path.join(run_dir, "correlation_factor_raw_test.npy")
    rho_path = os.path.join(run_dir, "rho_test.npy")
    if os.path.exists(factor_path):
        factor = np.load(factor_path).astype(np.float64)
    elif os.path.exists(rho_path):
        # single networks store rho and the unit loadings instead of the factor
        rho = ld("rho_test").astype(np.float64).reshape(len(y_true), -1)
        loading = (
            ld("loading_test").astype(np.float64).reshape(len(y_true), rho.shape[1], -1)
        )
        factor = (np.sqrt(sigma2) * rho)[..., None] * loading
    else:
        factor = None
    # Student-t heads store the degrees of freedom, sigma2 is then the squared t scale
    nu_path = os.path.join(run_dir, "nu_raw_test.npy")
    nu = (
        np.load(nu_path).astype(np.float64).reshape(mu.shape)
        if os.path.exists(nu_path)
        else None
    )
    return dict(
        mu=mu,
        sigma2=sigma2,
        y_true=y_true,
        factor=factor,
        nu=nu,
        momenta=momenta,
        mean=mean,
        std=std,
    )


# ---------------------------------------------------------------- observables


def pt(p):
    return np.hypot(p[..., 1], p[..., 2])


def inv_mass(p):
    m2 = p[..., 0] ** 2 - (p[..., 1:] ** 2).sum(-1)
    return np.sqrt(np.clip(m2, 0.0, None))


def rapidity(p):
    return 0.5 * np.log((p[..., 0] + p[..., 3]) / (p[..., 0] - p[..., 3]))


def delta_r(p, q):
    dphi = np.angle(
        np.exp(
            1j * (np.arctan2(p[..., 2], p[..., 1]) - np.arctan2(q[..., 2], q[..., 1]))
        )
    )
    return np.hypot(rapidity(p) - rapidity(q), dphi)


def observables(momenta):
    """Momenta ordered (g, g, photon, photon, g) with (E, px, py, pz)."""
    photons = momenta[:, 2:4]
    pt_photons = np.sort(pt(photons), axis=1)[:, ::-1]
    return {
        r"$p_{T,\gamma_1}$ [GeV]": pt_photons[:, 0],
        r"$p_{T,\gamma_2}$ [GeV]": pt_photons[:, 1],
        r"$m_{\gamma\gamma}$ [GeV]": inv_mass(photons.sum(axis=1)),
        r"$p_{T,j}$ [GeV]": pt(momenta[:, 4]),
    }


def histogram_sets(obs, n_bins=N_BINS):
    """Equal-population bins per observable, as lists of event indices."""
    sets, meta = [], []
    for name, x in obs.items():
        edges = np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_bins - 1)
        for b in range(n_bins):
            sets.append(np.flatnonzero(idx == b))
            meta.append((name, b, edges[b], edges[b + 1]))
    return sets, meta


def subset_sets(n_events, rng):
    """Disjoint random subsets: for each size n a random partition of the events into
    sums of n points, at most N_SUBSETS of them, so the subsets of one size share no event.
    """
    sets, sizes = [], []
    for n in SUBSET_SIZES:
        if n > n_events:
            continue
        order = rng.permutation(n_events)
        m = min(N_SUBSETS, n_events // n)
        sets += [order[k * n : (k + 1) * n] for k in range(m)]
        sizes += [n] * m
    return sets, np.array(sizes)


def neighbour_sets(coords, rng, kernel=None):
    """Disjoint sums of nearest neighbours in the scaled kernel coordinates, see the module docstring.
    Returns the sets, their sizes and, with a kernel, the mean n_xi within each set."""
    if kernel is not None:
        # coordinates in which the kernel is exp(-|u - u'|^2 / 2), so neighbours are close in correlation
        u = ((coords - kernel.mean) / kernel.std) @ kernel.metric.T
    else:
        u = (coords - coords.mean(0)) / coords.std(0)
    tree = cKDTree(u)
    n_events = len(u)
    sets, sizes = [], []
    for n in NEIGHBOUR_SIZES:
        m_max = min(N_SUBSETS, int(NEIGHBOUR_FRACTION * n_events) // n)
        used = np.zeros(n_events, bool)
        count = 0
        for anchor in rng.permutation(n_events):
            if count == m_max:
                break
            if used[anchor]:
                continue
            k = min(2 * n, n_events)
            while True:
                _, idx = tree.query(u[anchor], k=k)
                free = idx[~used[idx]]
                if len(free) >= n or k == n_events:
                    break
                k = min(2 * k, n_events)
            if len(free) < n:
                continue
            chosen = free[:n]
            used[chosen] = True
            sets.append(chosen)
            sizes.append(n)
            count += 1
    n_xi = None
    if kernel is not None:
        n_xi = np.array(
            [
                (np.exp(-0.5 * cdist(u[s], u[s], "sqeuclidean")).sum(1) - 1.0).mean()
                for s in sets
            ]
        )
    return sets, np.array(sizes, dtype=int), n_xi


def hist_count(res):
    """Independent histogram bins behind a coverage, those of one observable. Older
    results stored the bins of all observables together."""
    return N_BINS if res.get("n_hist_bins", N_BINS) > N_BINS else res["n_hist_bins"]


def binomial_error(p, m):
    """Binomial standard deviation of a coverage fraction with probability p on m
    independent sums. Taken at the nominal level, it is the scatter of a calibrated
    model, and unlike the observed fraction it does not vanish when all sums are covered.
    """
    p = np.asarray(p, float)
    return np.sqrt(p * (1.0 - p) / np.maximum(m, 1))


def membership(sets, n_events, weights):
    rows = np.concatenate([np.full(len(s), k) for k, s in enumerate(sets)])
    cols = np.concatenate(sets)
    return sparse.csr_matrix((weights[cols], (rows, cols)), shape=(len(sets), n_events))


def threads() -> int:
    """CPU cores of this process, COCOA_THREADS overrides."""
    if os.environ.get("COCOA_THREADS"):
        return max(1, int(os.environ["COCOA_THREADS"]))
    return (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )


def single_threaded_blas():
    """BLAS on one thread inside the replica threads, if threadpoolctl is installed."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return contextlib.nullcontext()
    return threadpool_limits(limits=1, user_api="blas")


# ---------------------------------------------------------------- amplitude space


def pit_values(mu, sigma2, y_true, nu=None):
    """CDF of the member mixture at the true value, per event. Gaussian members, or
    Student-t members with scale sqrt(sigma2) and nu degrees of freedom."""
    t = (y_true[:, None] - mu) / np.sqrt(sigma2)
    return (ndtr(t) if nu is None else stdtr(nu, t)).mean(axis=1)


def coverage_from_pit(pit, levels):
    return np.array([np.mean(np.abs(pit - 0.5) <= lvl / 2) for lvl in levels])


# ---------------------------------------------------------------- replicas


def correlated_shift(factor, members, z):
    """Shared latent shifts without an events x replicas x rank temporary."""
    if np.all(members == members[0]):
        return factor[:, members[0], :] @ z.T
    out = np.empty((len(factor), len(members)))
    for member in np.unique(members):
        chosen = np.flatnonzero(members == member)
        out[:, chosen] = factor[:, member, :] @ z[chosen].T
    return out


EVENT_BLOCK = 8192
REPLICA_CHUNK = 250


def replica_sums(
    run, matrices, variant, n_rep, rng, chunk=REPLICA_CHUNK, event_block=EVENT_BLOCK
):
    """
    Replica values of every linear functional, shape (n_rep, n_sets) per matrix.

    The events are split into blocks that run in threads. A block draws its independent
    noise from its own generator, fixed by the seed and the block, and shares the draws
    that couple the events (latent z, kernel feature weights w), so the replicas are the
    same for any number of threads. The kernel features of a block are evaluated once.
    """
    mu, sigma2, factor, nu = run["mu"], run["sigma2"], run["factor"], run.get("nu")
    n_events, n_members = mu.shape
    correlated = variant in ("full", "kernel") and factor is not None
    z = rng.standard_normal((n_rep, factor.shape[-1])) if correlated else None
    if variant == "kernel":
        features = FourierFeatures(
            run["kernel"].dim,
            run.get("n_features") or run["kernel"].n_features,
            rng.integers(2**62),
        )
        w = rng.standard_normal((features.n, n_rep))
        u = run["kernel"].scaled(run["momenta"])
    base = int(rng.integers(2**62))
    independent = sigma2
    if correlated:
        independent = np.clip(
            sigma2 - np.einsum("imr,imr->im", factor, factor), 0.0, None
        )
    columns = [sparse.csc_matrix(m) for m in matrices]

    def block(first):
        last = min(first + event_block, n_events)
        sums = [c[:, first:last] for c in columns]
        block_rng = np.random.default_rng([base, first])
        phi = features(u[first:last]) if variant == "kernel" else None
        partial = [np.empty((n_rep, m.shape[0])) for m in sums]
        for start in range(0, n_rep, chunk):
            stop = min(start + chunk, n_rep)
            members = np.arange(start, stop) % n_members
            # y stays C-ordered, as the sparse products need, unlike the fancy-indexed mu
            if variant == "epistemic":
                y = np.ascontiguousarray(mu[first:last, members])
            else:
                if variant == "kernel":
                    y = phi @ w[:, start:stop]
                else:
                    y = block_rng.standard_normal((last - first, stop - start))
                if nu is not None:
                    nu_b = nu[first:last, members]
                    y /= np.sqrt(block_rng.chisquare(nu_b) / nu_b)
                y *= np.sqrt(independent[first:last, members])
                y += mu[first:last, members]
                if correlated:
                    y += correlated_shift(factor[first:last], members, z[start:stop])
            y *= run["std"]
            y += run["mean"]
            np.exp(y, out=y)
            for p, m in zip(partial, sums):
                p[start:stop] = (m @ y).T
        return partial

    out = [np.zeros((n_rep, m.shape[0])) for m in matrices]
    firsts = list(range(0, n_events, event_block))
    n_threads = min(threads(), len(firsts))
    with single_threaded_blas(), ThreadPoolExecutor(n_threads) as pool:
        # waves of one block per thread, added in block order so the sums do not depend on timing
        for wave in range(0, len(firsts), n_threads):
            for partial in pool.map(block, firsts[wave : wave + n_threads]):
                for o, p in zip(out, partial):
                    o += p
    return out


def interval_coverage(samples, truth, levels):
    """Fraction of functionals whose truth lies in the central replica interval."""
    cov = []
    for lvl in levels:
        lo = np.quantile(samples, 0.5 - lvl / 2, axis=0)
        hi = np.quantile(samples, 0.5 + lvl / 2, axis=0)
        cov.append((truth >= lo) & (truth <= hi))
    return np.array(cov)


# ---------------------------------------------------------------- scores


def mixture_nll(mu, sigma2, y, nu=None):
    """Mean negative log density of the member mixture, per event."""
    r2 = (y[:, None] - mu) ** 2 / sigma2
    if nu is None:
        logp = -0.5 * (r2 + np.log(2 * np.pi * sigma2))
    else:
        logp = (
            gammaln(0.5 * (nu + 1))
            - gammaln(0.5 * nu)
            - 0.5 * np.log(nu * np.pi * sigma2)
            - 0.5 * (nu + 1) * np.log1p(r2 / nu)
        )
    m = logp.max(axis=1, keepdims=True)
    return float(-np.mean(m[:, 0] + np.log(np.exp(logp - m).mean(axis=1))))


def joint_nll(mu, sigma2, factor, y, rng, batch=1024, n_batches=50):
    """Mean per-event Gaussian NLL of random event batches under D + F F^T."""
    out = []
    batch = min(batch, len(y))
    for _ in range(n_batches):
        idx = rng.choice(len(y), size=batch, replace=False)
        r, s2 = y[idx] - mu[idx], sigma2[idx]
        if factor is None:
            out.append(0.5 * np.mean(r**2 / s2 + np.log(2 * np.pi * s2)))
            continue
        f = factor[idx]
        d = s2 - (f**2).sum(-1)
        g = f / np.sqrt(d)[:, None]
        cap = np.eye(f.shape[1]) + g.T @ g
        chol = np.linalg.cholesky(cap)
        u = np.linalg.solve(chol, g.T @ (r / np.sqrt(d)))
        quad = np.sum(r**2 / d) - np.sum(u**2)
        logdet = np.sum(np.log(d)) + 2 * np.sum(np.log(np.diag(chol)))
        out.append(0.5 * (quad + logdet + batch * np.log(2 * np.pi)) / batch)
    return float(np.mean(out))


def robust_width(x):
    lo, hi = np.percentile(x, [15.87, 84.13])
    return float(0.5 * (hi - lo))


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "run_dirs",
        nargs="+",
        help="one or more runs; several independent trainings are pooled as universes",
    )
    parser.add_argument(
        "--stage",
        type=int,
        default=None,
        help="stage of a cocoa-run directory, default: the last finished one",
    )
    parser.add_argument("--n_rep", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--features",
        type=int,
        default=None,
        help="random Fourier features of the kernel variant, default: as stored by stage 6",
    )
    parser.add_argument(
        "--per_member",
        action="store_true",
        help="treat every member or draw as its own surrogate and average the results",
    )
    parser.add_argument(
        "--out",
        default="coverage_pooled.json",
        help="where the pooled result of several runs is written",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    per_run = [evaluate_run(d, args, rng) for d in args.run_dirs]
    if len(per_run) > 1:
        pooled = average_results(per_run)
        pooled["run_dirs"] = [os.path.abspath(d) for d in args.run_dirs]
        pooled["universe_spread"] = universe_spread(per_run)
        with open(args.out, "w") as f:
            json.dump(pooled, f, indent=2)
        print(f"\n==== pooled over {len(per_run)} universes, written to {args.out}")
        print_summary(pooled)
        print_spread(pooled["universe_spread"])


def evaluate_run(run_dir, args, rng):
    full_run = load_run(run_dir, args.stage)
    full_run["n_features"] = getattr(args, "features", None)
    if not args.per_member:
        results, plot_args = evaluate(full_run, args.n_rep, rng)
    else:
        all_results = []
        for m in range(full_run["mu"].shape[1]):
            single = dict(
                full_run,
                mu=full_run["mu"][:, m : m + 1],
                sigma2=full_run["sigma2"][:, m : m + 1],
                factor=(
                    None
                    if full_run["factor"] is None
                    else full_run["factor"][:, m : m + 1]
                ),
            )
            res, args_m = evaluate(single, args.n_rep, rng)
            all_results.append(res)
            if m == 0:
                plot_args = args_m
        results = average_results(all_results)
        results["per_member"] = True
    results["run_dir"] = os.path.abspath(run_dir)
    suffix = f"_stage{full_run['stage']}" if "stage" in full_run else ""
    suffix += "_per_member" if args.per_member else ""
    with open(os.path.join(run_dir, f"coverage{suffix}.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n==== {run_dir}")
    print_summary(results)
    make_plots(run_dir, *plot_args, suffix=suffix)
    return results


def universe_spread(items):
    """Standard deviation across universes of the 68% observable coverages."""
    spread = {}
    for wname, per_variant in items[0]["observables"].items():
        for variant, entry in per_variant.items():
            keys = (
                [("hist", lambda r: r["histogram_bins"]["0.683"])]
                + [
                    (f"n={n}", lambda r, n=n: r["subsets"][n]["0.683"])
                    for n in entry["subsets"]
                ]
                + [
                    (f"nn={n}", lambda r, n=n: r["neighbours"][n]["0.683"])
                    for n in entry.get("neighbours", {})
                ]
            )
            spread[f"{wname}/{variant}"] = {
                k: float(
                    np.std([get(it["observables"][wname][variant]) for it in items])
                )
                for k, get in keys
            }
    return spread


def print_spread(spread):
    print("\nSpread of the 68% coverage across universes")
    for key, vals in spread.items():
        print(f"  {key:20s} " + "  ".join(f"{k}: {v:.2f}" for k, v in vals.items()))


def average_results(items):
    first = items[0]
    if isinstance(first, dict):
        return {k: average_results([it[k] for it in items]) for k in first}
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return float(np.mean(items))
    return first


def evaluate(run, n_rep, rng):
    n_events, n_members = run["mu"].shape
    a_true = np.exp(run["std"] * run["y_true"] + run["mean"])
    has_corr = run["factor"] is not None
    variants = ["full", "diagonal"] if has_corr else ["diagonal"]
    if (
        n_members > 1
    ):  # with one network the epistemic replicas all equal its prediction
        variants.append("epistemic")
    if run.get("kernel") is not None:
        variants.insert(0, "kernel")
    print(
        f"{n_events} test events, {n_members} members, correlated: {has_corr}, "
        f"kernel: {run.get('kernel') is not None}"
    )
    factor1 = None if run["factor"] is None else run["factor"][:, 0]

    # amplitude space
    nu = run.get("nu")
    pit = pit_values(run["mu"], run["sigma2"], run["y_true"], nu)
    nominal = np.linspace(0.05, 0.99, 48)
    observed = coverage_from_pit(pit, nominal)
    amp_cov = dict(zip(map(str, LEVELS), coverage_from_pit(pit, LEVELS).tolist()))
    amp_cov_epi = dict(
        zip(
            map(str, LEVELS),
            coverage_from_pit(
                pit_values(
                    run["mu"], np.full_like(run["sigma2"], 1e-12), run["y_true"]
                ),
                LEVELS,
            ).tolist(),
        )
    )
    pred_mean = run["mu"].mean(axis=1)
    if n_members == 1:
        # Gaussianised pulls: a standard normal exactly when the predictive is calibrated
        pulls = ndtri(np.clip(pit, 1e-15, 1 - 1e-15))
    else:
        pred_var = run["sigma2"].mean(axis=1) + run["mu"].var(axis=1)
        pulls = (run["y_true"] - pred_mean) / np.sqrt(pred_var)
    rel_err = np.exp(run["std"] * (pred_mean - run["y_true"])) - 1.0

    # observable space
    obs = observables(run["momenta"])
    hist, hist_meta = histogram_sets(obs)
    subs, sub_sizes = subset_sets(n_events, rng)
    nbrs, nbr_sizes, nbr_nxi = neighbour_sets(
        physical_coordinates(run["momenta"]),
        np.random.default_rng(NEIGHBOUR_SEED),
        run.get("kernel"),
    )
    a_ref = np.exp(run["std"] * run["mu"].mean(axis=1) + run["mean"])
    weights = {"flat": np.ones(n_events), "relative": 1.0 / a_ref}
    mats, truths = [], []
    for w in weights.values():
        for sets in (hist, subs, nbrs):
            m = membership(sets, n_events, w)
            mats.append(m)
            truths.append(m @ a_true)

    results = {
        "n_events": n_events,
        "n_members": n_members,
        "n_rep": n_rep,
        # number of sums behind each coverage, for the binomial uncertainty
        # bins of different observables share events: count those of one observable
        "n_hist_bins": N_BINS,
        "subset_counts": {
            str(n): int(np.sum(sub_sizes == n)) for n in np.unique(sub_sizes)
        },
        "neighbour_counts": {
            str(n): int(np.sum(nbr_sizes == n)) for n in np.unique(nbr_sizes)
        },
        "amplitude": {
            "coverage_total": amp_cov,
            "coverage_epistemic_only": amp_cov_epi,
            "pull_mean": float(pulls.mean()),
            "pull_std": float(pulls.std()),
            "pull_width_68": robust_width(pulls),
            "rel_error_abs_median": float(np.median(np.abs(rel_err))),
            "rel_error_abs_p99": float(np.percentile(np.abs(rel_err), 99)),
            "nll_per_event": mixture_nll(run["mu"], run["sigma2"], run["y_true"], nu),
            "tail_fraction_3sigma": float(np.mean(np.abs(pulls) > 3)),
        },
        "observables": {},
    }
    if nbr_nxi is not None:
        results["neighbour_n_xi"] = {
            str(n): float(np.median(nbr_nxi[nbr_sizes == n]))
            for n in np.unique(nbr_sizes)
        }
    if n_members == 1 and nu is None:
        # proper score of the joint predictive on random batches, with and without correlations
        results["amplitude"]["joint_nll_per_event"] = joint_nll(
            run["mu"][:, 0], run["sigma2"][:, 0], factor1, run["y_true"], rng
        )
        if factor1 is not None:
            results["amplitude"]["joint_nll_per_event_diagonal"] = joint_nll(
                run["mu"][:, 0], run["sigma2"][:, 0], None, run["y_true"], rng
            )
    store = {}
    for variant in variants:
        t0 = time.perf_counter()
        print(f"INFO: coverage variant {variant}: {n_rep} replicas (CPU)", flush=True)
        sums = replica_sums(run, mats, variant, n_rep, rng)
        for k, wname in enumerate(weights):
            h_s, s_s, n_s = sums[3 * k], sums[3 * k + 1], sums[3 * k + 2]
            h_t, s_t, n_t = truths[3 * k], truths[3 * k + 1], truths[3 * k + 2]
            h_cov = interval_coverage(h_s, h_t, LEVELS)
            s_cov = interval_coverage(s_s, s_t, LEVELS)
            n_cov = interval_coverage(n_s, n_t, LEVELS)
            lo, hi = np.quantile(h_s, [0.1587, 0.8413], axis=0)
            entry = {
                "histogram_bins": dict(
                    zip(map(str, LEVELS), h_cov.mean(axis=1).tolist())
                ),
                "histogram_rel_halfwidth_68": float(np.median(0.5 * (hi - lo) / h_t)),
                "subsets": {
                    str(n): dict(
                        zip(
                            map(str, LEVELS),
                            s_cov[:, sub_sizes == n].mean(axis=1).tolist(),
                        )
                    )
                    for n in np.unique(sub_sizes)
                },
                "neighbours": {
                    str(n): dict(
                        zip(
                            map(str, LEVELS),
                            n_cov[:, nbr_sizes == n].mean(axis=1).tolist(),
                        )
                    )
                    for n in np.unique(nbr_sizes)
                },
            }
            results["observables"].setdefault(wname, {})[variant] = entry
            store[(variant, wname)] = (h_s, h_t, s_cov)
            store[("neighbours", variant, wname)] = n_cov
        print(
            f"INFO: coverage variant {variant} finished in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    store["neighbour_sizes"] = nbr_sizes
    return results, (
        nominal,
        observed,
        pulls,
        store,
        hist_meta,
        sub_sizes,
        variants,
        list(weights),
        obs,
    )


def print_summary(res):
    a = res["amplitude"]
    print("\nAmplitude space (per event)")
    print(
        f"  coverage total      68%: {a['coverage_total']['0.683']:.3f}"
        f"   95%: {a['coverage_total']['0.954']:.3f}"
    )
    print(
        f"  coverage epistemic  68%: {a['coverage_epistemic_only']['0.683']:.3f}"
        f"   95%: {a['coverage_epistemic_only']['0.954']:.3f}"
    )
    print(
        f"  pulls mean {a['pull_mean']:+.3f}  std {a['pull_std']:.3f}"
        f"  68% width {a['pull_width_68']:.3f}"
    )
    print(
        f"  |rel. error| median {a['rel_error_abs_median']:.2e}  99% {a['rel_error_abs_p99']:.2e}"
    )
    print(f"  |pull| > 3: {a['tail_fraction_3sigma']:.4f} (Gaussian 0.0027)")
    print(f"  NLL per event {a['nll_per_event']:+.4f}", end="")
    if "joint_nll_per_event" in a:
        print(f"   joint NLL per event {a['joint_nll_per_event']:+.4f}", end="")
    if "joint_nll_per_event_diagonal" in a:
        print(
            f" (without correlations {a['joint_nll_per_event_diagonal']:+.4f})", end=""
        )
    print()
    for wname, per_variant in res["observables"].items():
        print(f"\nObservable space, weights = {wname}  (68% / 95% coverage)")
        sizes = list(next(iter(per_variant.values()))["subsets"])
        header = "  variant      hist bins  width  " + "  ".join(
            f"n={n:>5s}" for n in sizes
        )
        print(header)
        if "subset_counts" in res:
            counts = res["subset_counts"]
            print(
                f"  independent sums: bins {hist_count(res):.0f}, "
                + ", ".join(f"n={n}: {counts[n]:.0f}" for n in sizes)
            )
        for variant, e in per_variant.items():
            hb = e["histogram_bins"]
            row = f"  {variant:11s}  {hb['0.683']:.2f}/{hb['0.954']:.2f}  {e['histogram_rel_halfwidth_68']:.0e}  "
            row += "  ".join(
                f"{e['subsets'][n]['0.683']:.2f}/{e['subsets'][n]['0.954']:.2f}"
                for n in sizes
            )
            print(row)
        nsizes = list(next(iter(per_variant.values())).get("neighbours", {}))
        if nsizes:
            line = "  nearest-neighbour sums: " + ", ".join(
                f"n={n}: {res['neighbour_counts'][n]:.0f}" for n in nsizes
            )
            if "neighbour_n_xi" in res:
                line += ", median n_xi " + ", ".join(
                    f"{res['neighbour_n_xi'][n]:.1f}" for n in nsizes
                )
            print(line)
            for variant, e in per_variant.items():
                print(
                    f"  {variant:11s}  "
                    + "  ".join(
                        f"n={n}: {e['neighbours'][n]['0.683']:.2f}/{e['neighbours'][n]['0.954']:.2f}"
                        for n in nsizes
                    )
                )


def make_plots(
    run_dir,
    nominal,
    observed,
    pulls,
    store,
    hist_meta,
    sub_sizes,
    variants,
    weight_names,
    obs,
    suffix="",
):
    colors = {"full": "C0", "diagonal": "C1", "epistemic": "C2", "kernel": "C3"}

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    axs[0].plot(nominal, observed, color="C0")
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[0].set(
        xlabel="nominal coverage",
        ylabel="observed coverage",
        title="amplitude space, per event",
    )
    x = np.linspace(-5, 5, 201)
    axs[1].hist(np.clip(pulls, -5, 5), bins=x[::4], density=True, histtype="step")
    axs[1].plot(x, np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi), "k--", lw=0.8)
    axs[1].set(xlabel="pull", ylabel="density", yscale="log", ylim=(1e-4, 1))
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, f"coverage_amplitude{suffix}.pdf"))
    plt.close(fig)

    sizes = np.unique(sub_sizes)
    fig, axs = plt.subplots(
        1, len(weight_names), figsize=(4.5 * len(weight_names), 3.8), squeeze=False
    )
    for ax, wname in zip(axs[0], weight_names):
        for variant in variants:
            s_cov = store[(variant, wname)][2]
            for k, (lvl, ls) in enumerate(zip(LEVELS, ("-", "--"))):
                cov = np.array([s_cov[k, sub_sizes == n].mean() for n in sizes])
                err = binomial_error(
                    lvl, np.array([np.sum(sub_sizes == n) for n in sizes])
                )
                ax.errorbar(
                    sizes,
                    cov,
                    yerr=err,
                    ls=ls,
                    marker="o",
                    ms=3,
                    capsize=2,
                    color=colors[variant],
                    label=f"{variant}" if k == 0 else None,
                )
            for lvl in LEVELS:
                ax.axhline(lvl, color="k", lw=0.6, ls=":")
        ax.set(
            xscale="log",
            ylim=(0, 1.02),
            xlabel="events per sum n",
            ylabel="coverage (solid 68%, dashed 95%)",
            title=f"weights: {wname}",
        )
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, f"coverage_subsets{suffix}.pdf"))
    plt.close(fig)

    nbr_sizes = store.get("neighbour_sizes")
    if nbr_sizes is not None and len(nbr_sizes):
        nsizes = np.unique(nbr_sizes)
        fig, axs = plt.subplots(
            1, len(weight_names), figsize=(4.5 * len(weight_names), 3.8), squeeze=False
        )
        for ax, wname in zip(axs[0], weight_names):
            for variant in variants:
                n_cov = store[("neighbours", variant, wname)]
                for k, (lvl, ls) in enumerate(zip(LEVELS, ("-", "--"))):
                    cov = np.array([n_cov[k, nbr_sizes == n].mean() for n in nsizes])
                    err = binomial_error(
                        lvl, np.array([np.sum(nbr_sizes == n) for n in nsizes])
                    )
                    ax.errorbar(
                        nsizes,
                        cov,
                        yerr=err,
                        ls=ls,
                        marker="o",
                        ms=3,
                        capsize=2,
                        color=colors[variant],
                        label=f"{variant}" if k == 0 else None,
                    )
            for lvl in LEVELS:
                ax.axhline(lvl, color="k", lw=0.6, ls=":")
            ax.set(
                xscale="log",
                ylim=(0, 1.02),
                xlabel="nearest neighbours per sum n",
                ylabel="coverage (solid 68%, dashed 95%)",
                title=f"weights: {wname}",
            )
            ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(run_dir, f"coverage_neighbours{suffix}.pdf"))
        plt.close(fig)

    names = list(obs)
    for wname in weight_names:
        fig, axs = plt.subplots(1, len(names), figsize=(4 * len(names), 3.6))
        for ax, name in zip(axs, names):
            sel = np.array([m[0] == name for m in hist_meta])
            centers = np.array([0.5 * (m[2] + m[3]) for m in hist_meta])[sel]
            for variant in variants:
                h_s, h_t, _ = store[(variant, wname)]
                ratio = h_s[:, sel] / h_t[sel]
                lo, mid, hi = np.quantile(ratio, [0.1585, 0.5, 0.8415], axis=0)
                ax.fill_between(
                    centers,
                    lo,
                    hi,
                    step="mid",
                    alpha=0.3,
                    color=colors[variant],
                    label=variant,
                )
                ax.step(centers, mid, where="mid", color=colors[variant], lw=0.8)
            ax.axhline(1.0, color="k", lw=0.8)
            ax.set(xlabel=name, ylabel="surrogate / truth (68%)", xscale="log")
        axs[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"equal-population bins, weights: {wname}")
        fig.tight_layout()
        fig.savefig(os.path.join(run_dir, f"coverage_observables_{wname}{suffix}.pdf"))
        plt.close(fig)


if __name__ == "__main__":
    main()
