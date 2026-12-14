"""
Gaussian likelihood of residuals with a low-rank correlated covariance.

For a batch of B points with residuals r_i, widths sigma_i and factors F_ia (rank R),
the covariance is

    Sigma_ij = delta_ij D_i + sum_a F_ia F_ja ,   D_i = sigma_i^2 - sum_a F_ia^2 .

The network predicts F_ia = sigma_i rho_i u_ia with 0 <= rho_i < rho_max < 1 and unit
loading vectors u_ia, so D_i = sigma_i^2 (1 - rho_i^2) > 0. The negative log-likelihood per
point,

    L = 1 / (2B) [ sum_ij r_i (Sigma^-1)_ij r_j + log det Sigma + B log 2 pi ] ,

is evaluated with the Woodbury identity and the matrix determinant lemma, at a cost
B R^2. For R = 0 it is the heteroscedastic loss.

Network output layout, per point and member:
    raw[..., 0]   mean mu
    raw[..., 1]   log sigma^2
    raw[..., 2]   gate of rho                (only for R > 0)
    raw[..., 3:]  raw loading vector, R entries (only for R > 0)
"""

import math

import torch
import torch.nn.functional as F

# Floor of log sigma^2 per dtype. float32 resolves a standardised target to about
# exp(-30 / 2) = 3e-7, so smaller widths are meaningless. float64 resolves about 1e-16,
# there the floor exp(-50 / 2) = 1e-11 lies far below any error and only guards against collapse.
LOGS2_MIN: dict[torch.dtype, float] = {torch.float32: -30.0, torch.float64: -50.0}
LOGS2_MAX: float = 11.0
LOG_2PI: float = math.log(2.0 * math.pi)


def bound_logs2(raw: torch.Tensor) -> torch.Tensor:
    """
    log sigma^2 from the raw output, with a soft floor at LOGS2_MIN of its dtype and a hard cap
    at LOGS2_MAX. Above the floor it equals the raw output up to exp(-(raw - floor)). Below the
    floor the gradient decays smoothly instead of vanishing, so a width pushed under it can come back.
    """
    floor = LOGS2_MIN[raw.dtype]
    return (floor + F.softplus(raw - floor)).clamp(max=LOGS2_MAX)


def n_outputs(rank: int) -> int:
    """Number of network outputs for a network with mean, width and rank-R correlations."""
    return 2 if rank == 0 else 3 + rank


def gate_bias(rho_max: float, rho_init: float) -> float:
    """Bias of the gate such that a zero raw gate gives rho = rho_init."""
    if not 0.0 < rho_init < rho_max < 1.0:
        raise ValueError("need 0 < rho_init < rho_max < 1")
    p = rho_init / rho_max
    return math.log(p / (1.0 - p))


def correlation(raw_gate, raw_loading, rho_max: float, bias: float):
    """rho = rho_max sigmoid(gate + bias) and unit loading vectors."""
    rho = rho_max * torch.sigmoid(raw_gate + bias)
    loading = F.normalize(raw_loading, p=2, dim=-1, eps=1.0e-8)
    return rho, loading


def unpack(raw, rank: int, rho_max: float = 0.95, bias: float = 0.0):
    """Split raw outputs into mu, log sigma^2 and, for R > 0, rho and loadings."""
    mu = raw[..., 0]
    logs2 = bound_logs2(raw[..., 1])
    if rank == 0:
        return mu, logs2, None, None
    rho, loading = correlation(raw[..., 2], raw[..., 3:], rho_max, bias)
    return mu, logs2, rho, loading


def factor(logs2, rho, loading):
    """F_ia = sigma_i rho_i u_ia."""
    return (torch.exp(0.5 * logs2) * rho)[..., None] * loading


def nll(residual, logs2, fac=None):
    """
    Mean negative log-likelihood per point of one batch.

    residual, logs2: [..., B]; fac: [..., B, R] or None. Leading dimensions (ensemble
    members) are kept, so the result has shape [...].
    """
    if fac is None:
        return 0.5 * (residual.pow(2) * torch.exp(-logs2) + logs2 + LOG_2PI).mean(-1)
    n = residual.shape[-1]
    s2 = torch.exp(logs2)
    d = (s2 - fac.pow(2).sum(-1)).clamp_min(1.0e-12 * s2)
    w = fac / d[..., None]                                    # D^-1 F
    eye = torch.eye(fac.shape[-1], dtype=fac.dtype, device=fac.device)
    m = eye + fac.transpose(-1, -2) @ w                      # I + F^T D^-1 F
    chol = torch.linalg.cholesky(m)
    v = (w.transpose(-1, -2) @ residual[..., None])          # F^T D^-1 r
    v = torch.linalg.solve_triangular(chol, v, upper=False)
    quad = (residual.pow(2) / d).sum(-1) - v.pow(2).sum((-2, -1))
    logdet = torch.log(d).sum(-1) + 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    return 0.5 * (quad + logdet) / n + 0.5 * LOG_2PI


def condition_latent(fac, d, residual):
    """
    Gaussian posterior of the latent z shared by all points, for residuals
    r_i = sum_a F_ia z_a + sqrt(D_i) eps_i with z ~ N(0, 1) and eps_i ~ N(0, 1):

        (Lambda^-1)_ab = delta_ab + sum_i F_ia F_ib / D_i ,
        zhat_a = sum_b Lambda_ab sum_i F_ib r_i / D_i .

    Returns zhat [R] and Lambda [R, R].
    """
    g = fac / d[:, None]
    eye = torch.eye(fac.shape[1], dtype=fac.dtype, device=fac.device)
    lam = torch.linalg.inv(eye + fac.T @ g)
    lam = 0.5 * (lam + lam.T)
    return lam @ (g.T @ residual), lam
