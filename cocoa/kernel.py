"""
Local correlations of the surrogate error, stage 6 (step 4 of the paper).

The independent part of the covariance, delta_ij D_i, treats the errors at two phase-space
points as independent however close the points are. The surrogate and the amplitude are both
smooth functions of phase space, so their difference is smooth too, and the errors at close
points are correlated. The kernel stage replaces delta_ij by a Gaussian kernel,

    Sigma_ij = sqrt(D_i) K_ij sqrt(D_j) + sum_a F_ia F_ja ,
    K_ij = exp(-1/2 sum_k (u_ik - u_jk)^2 / xi_k^2) ,

in the physical coordinates u_k of a point: the logarithms of the invariants s_kl / s_hat of all
pairs other than the incoming one, log s_hat, the rapidity of the incoming pair and the azimuth
of the first final-state particle as (cos phi, sin phi), standardised with the training split
(the held-out rows, if training rows are held out). They separate the overall scale, the boost
and the orientation from the shape of the event. The amplitude does not depend on the azimuth,
but the network sees it, and its error can.

The lengths xi_k are the only parameters. They are fitted on pairs of nearest neighbours among
the training points with the bivariate normal likelihood of the two residuals, whose
correlation is

    rho_ij = (sum_a F_ia F_ja + K_ij sqrt(D_i D_j)) / (sigma_i sigma_j) .

Replicas that are smooth functions of phase space follow from random Fourier features,

    g(x) = sum_m psi_m(x) nu_m ,   psi_m(x) = cos(sum_k omega_mk u_k(x) / xi_k + b_m) / norm ,

with omega_mk ~ N(0, 1), b_m ~ U(0, 2 pi) fixed for all replicas, nu_m ~ N(0, 1) drawn per
replica, and the norm chosen such that sum_m psi_m(x)^2 = 1. Then <g(x)> = 0, <g(x)^2> = 1 and
<g(x) g(x')> = K(x, x') up to corrections of order 1 / sqrt(N_psi) for N_psi features.
The symbols are those of the paper. In the code the lengths xi_k are `lengths`, the kernel
values K_ij are `c`, the features psi_m are `phi` and their weights nu_m are `w`.
"""

import itertools
import os

import numpy as np
import torch


def physical_coordinates(momenta: np.ndarray) -> np.ndarray:
    """
    log(s_kl / s_hat) for all pairs (k, l) of particles other than (0, 1), log s_hat, the
    rapidity of the incoming pair and (cos phi, sin phi) of particle 2, for momenta [N, n, 4]
    with (E, px, py, pz) and the two incoming particles first. s_kl = 2 p_k . p_l, so all
    particles are taken massless.
    """
    pairs = list(itertools.combinations(range(momenta.shape[1]), 2))
    s = np.stack(
        [
            2.0
            * (
                momenta[:, k, 0] * momenta[:, l, 0]
                - (momenta[:, k, 1:] * momenta[:, l, 1:]).sum(-1)
            )
            for k, l in pairs
        ],
        axis=1,
    )
    shat = s[:, 0]
    p = momenta[:, 0] + momenta[:, 1]
    y = 0.5 * np.log((p[:, 0] + p[:, 3]) / (p[:, 0] - p[:, 3]))
    phi = np.arctan2(momenta[:, 2, 2], momenta[:, 2, 1])
    return np.column_stack(
        [np.log(s[:, 1:] / shat[:, None]), np.log(shat), y, np.cos(phi), np.sin(phi)]
    )


def coordinate_names(n_particles: int = 5):
    pairs = list(itertools.combinations(range(n_particles), 2))[1:]
    return [f"log s{k}{l}/s_hat" for k, l in pairs] + [
        "log s_hat",
        "y",
        "cos phi2",
        "sin phi2",
    ]


class Kernel:
    """
    Gaussian kernel c = exp(-1/2 |L (u - u')|^2) in the standardised physical coordinates u, with a
    lower triangular metric L. A diagonal L = diag(1 / l_k) has one length per coordinate.
    """

    def __init__(self, metric, mean, std, base_stage: int = 0, n_features: int = 2000):
        self.metric = np.asarray(metric, dtype=np.float64)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.base_stage, self.n_features = int(base_stage), int(n_features)

    @classmethod
    def diagonal(cls, lengths, mean, std, **kw) -> "Kernel":
        return cls(
            np.diag(1.0 / np.asarray(lengths, dtype=np.float64)), mean, std, **kw
        )

    @property
    def dim(self) -> int:
        return len(self.metric)

    @property
    def lengths(self) -> np.ndarray:
        """Length along each standardised coordinate, with all others fixed."""
        return 1.0 / np.sqrt((self.metric**2).sum(0))

    def scaled(self, momenta: np.ndarray) -> np.ndarray:
        """Coordinates L u, in which c = exp(-|v - v'|^2 / 2)."""
        return ((physical_coordinates(momenta) - self.mean) / self.std) @ self.metric.T

    def physical_lengths(self) -> np.ndarray:
        """Lengths in the unstandardised coordinates, e.g. in log s_hat and in rapidity."""
        return self.lengths * self.std

    @staticmethod
    def corr(ua: np.ndarray, ub: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * ((ua - ub) ** 2).sum(-1))

    def save(self, path: str):
        np.savez(
            path,
            metric=self.metric,
            lengths=self.lengths,
            mean=self.mean,
            std=self.std,
            base_stage=self.base_stage,
            n_features=self.n_features,
        )

    @classmethod
    def load(cls, run_dir: str) -> "Kernel":
        with np.load(os.path.join(run_dir, "stage6", "kernel.npz")) as f:
            metric = f["metric"] if "metric" in f.files else np.diag(1.0 / f["lengths"])
            return cls(
                metric, f["mean"], f["std"], int(f["base_stage"]), int(f["n_features"])
            )


# ------------------------------------------------------------------ fit


def neighbour_pairs(
    u: np.ndarray, neighbours: int, anchors, rng, device="cpu", chunk: int = 512
):
    """
    Index pairs (i, j) of `neighbours` nearest neighbours j of every anchor point i, among all
    points, in the Euclidean distance of u. anchors: number of random anchor points, None for all.
    """
    n = len(u)
    idx = (
        np.arange(n)
        if anchors is None or anchors >= n
        else np.sort(rng.choice(n, int(anchors), replace=False))
    )
    x = torch.as_tensor(u, dtype=torch.float32, device=device)
    nbr = []
    for start in range(0, len(idx), chunk):
        rows = torch.as_tensor(idx[start : start + chunk], device=device)
        d = torch.cdist(x[rows], x)
        d[torch.arange(len(rows), device=device), rows] = float(
            "inf"
        )  # not the point itself
        nbr.append(torch.topk(d, neighbours, largest=False).indices.cpu())
    j = torch.cat(nbr).reshape(-1).numpy()
    return np.repeat(idx, neighbours), j


def pair_terms(i, j, residual, sigma2, fac=None, clip: float = 4.0):
    """
    Normalised residuals t_i, t_j, clipped at +-clip, and the two parts of the pair correlation,
    rho = a + b c with a = F_i . F_j / (sigma_i sigma_j) and b = sqrt(D_i D_j) / (sigma_i sigma_j).
    """
    sigma = np.sqrt(sigma2)
    t = np.clip(residual / sigma, -clip, clip)
    if fac is None:
        a = np.zeros(len(i))
        b = np.ones(len(i))
    else:
        d = np.clip(sigma2 - (fac**2).sum(-1), 0.0, None)
        a = (fac[i] * fac[j]).sum(-1) / (sigma[i] * sigma[j])
        b = np.sqrt(d[i] * d[j]) / (sigma[i] * sigma[j])
    return t[i], t[j], a, b


def pair_nll(c, ti, tj, a, b):
    """Mean bivariate normal NLL of the pairs, without the constant log 2 pi."""
    rho = (a + b * c).clamp(-0.999, 0.999)
    return (
        0.5 * torch.log1p(-(rho**2))
        + (ti**2 - 2 * rho * ti * tj + tj**2) / (2 * (1 - rho**2))
    ).mean()


def fit_metric(
    u,
    pairs,
    terms,
    full: bool = False,
    steps: int = 500,
    lr: float = 0.05,
    init: float = 0.5,
    device="cpu",
):
    """
    Metric L of the Gaussian kernel in the coordinates u that minimises the pair likelihood, first
    diagonal, then, if full, lower triangular starting from the diagonal one.
    Returns L and the mean pair NLL with the kernel and without (c = 0).
    """
    i, j = pairs
    dx = torch.as_tensor(u[i] - u[j], dtype=torch.float64, device=device)
    dx2 = dx**2
    ti, tj, a, b = (
        torch.as_tensor(v, dtype=torch.float64, device=device) for v in terms
    )

    def run(params, r2):
        opt = torch.optim.Adam(params, lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            loss = pair_nll(torch.exp(-0.5 * r2()), ti, tj, a, b)
            loss.backward()
            opt.step()

    log_l = torch.full(
        (u.shape[1],),
        float(np.log(init)),
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    run([log_l], lambda: (dx2 * torch.exp(-2 * log_l)).sum(1))
    if full:
        diag = (-log_l).detach().clone().requires_grad_(True)
        lower = torch.zeros(
            u.shape[1],
            u.shape[1],
            dtype=torch.float64,
            device=device,
            requires_grad=True,
        )

        def metric():
            return torch.tril(lower, -1) + torch.diag(torch.exp(diag))

        run([diag, lower], lambda: (dx @ metric().T).pow(2).sum(1))
        L = metric().detach()
    else:
        L = torch.diag(torch.exp(-log_l)).detach()
    with torch.no_grad():
        final = pair_nll(
            torch.exp(-0.5 * (dx @ L.T).pow(2).sum(1)), ti, tj, a, b
        ).item()
        none = pair_nll(torch.zeros_like(ti), ti, tj, a, b).item()
    return L.cpu().numpy(), final, none


def fit_lengths(
    u, pairs, terms, steps: int = 500, lr: float = 0.05, init: float = 0.5, device="cpu"
):
    """Diagonal fit, the lengths l_k and the mean pair NLL with the kernel and without."""
    L, final, none = fit_metric(u, pairs, terms, False, steps, lr, init, device)
    return 1.0 / np.diag(L), final, none


def pair_score(u_scaled, pairs, terms):
    """Mean pair NLL of given pairs under a fitted kernel, with the kernel and without."""
    i, j = pairs
    c = torch.as_tensor(Kernel.corr(u_scaled[i], u_scaled[j]))
    ti, tj, a, b = (torch.as_tensor(v, dtype=torch.float64) for v in terms)
    return (
        pair_nll(c, ti, tj, a, b).item(),
        pair_nll(torch.zeros_like(c), ti, tj, a, b).item(),
    )


def variance_growth(
    u_scaled: np.ndarray, sd: np.ndarray, n_rows: int, rng, chunk: int = 256
) -> float:
    """
    Relative growth of the variance of the sum over all points of a sample through the kernel,

        G = sum_ij sd_i c_ij sd_j / sum_i sd_i^2 - 1 ,

    with sd_i = sqrt(D_i). The rows i are drawn with probability sd_i^2 / sum_k sd_k^2, which makes
    G the mean of sum_{j != i} c_ij sd_j / sd_i over the drawn rows, without bias and with little
    noise even if a few large widths dominate. For a sample that fills the same region more densely,
    G grows in proportion to the number of points.
    """
    w2 = sd**2 / (sd**2).sum()
    rows = rng.choice(len(sd), n_rows, replace=True, p=w2)
    x, w = torch.as_tensor(u_scaled), torch.as_tensor(sd, dtype=torch.float64)
    total = 0.0
    for start in range(0, len(rows), chunk):
        r = torch.as_tensor(rows[start : start + chunk])
        c = torch.exp(-0.5 * torch.cdist(x[r], x) ** 2)
        total += float(((c @ w - w[r]) / w[r]).sum())
    return total / len(rows)


# ------------------------------------------------------------------ smooth random functions


class FourierFeatures:
    """
    Random Fourier features of the Gaussian kernel exp(-|u - u'|^2 / 2) in scaled coordinates,
    normalised to unit length per point. The features are fixed by the seed.
    """

    def __init__(self, dim: int, n_features: int, seed):
        rng = np.random.default_rng(seed)
        self.omega = rng.standard_normal((dim, n_features))
        self.phase = rng.uniform(0.0, 2.0 * np.pi, n_features)

    @property
    def n(self) -> int:
        return len(self.phase)

    def __call__(self, u_scaled: np.ndarray) -> np.ndarray:
        phi = np.cos(u_scaled @ self.omega + self.phase)
        return phi / np.linalg.norm(phi, axis=1, keepdims=True)

    def noise(
        self, u_scaled: np.ndarray, w: np.ndarray, chunk: int = 4096
    ) -> np.ndarray:
        """g [N, K] = phi(u) w for weights w [M, K], in chunks of points."""
        return np.concatenate(
            [self(u_scaled[s : s + chunk]) @ w for s in range(0, len(u_scaled), chunk)]
        )


def replica_draws(seed: int, replicas, n_features: int, rank: int):
    """
    Feature weights w [M, K] and latent vectors z [K, R] of the replicas r in `replicas`, each
    drawn from its own generator seeded by (seed, r), so a replica does not depend on the others.
    """
    w, z = np.empty((n_features, len(replicas))), np.empty((len(replicas), rank))
    for k, r in enumerate(replicas):
        rng = np.random.default_rng([int(seed), int(r)])
        w[:, k] = rng.standard_normal(n_features)
        z[k] = rng.standard_normal(rank)
    return w, z
