import math

import torch
from torch.distributions import MultivariateNormal

from cocoa.likelihood import condition_latent, factor, gate_bias, n_outputs, nll, unpack


def random_model(batch=7, rank=3, members=2):
    raw = torch.randn(members, batch, n_outputs(rank))
    return raw, torch.randn(batch)


def test_woodbury_matches_dense_gaussian():
    rank = 3
    raw, y = random_model(rank=rank)
    mu, logs2, rho, loading = unpack(raw, rank, 0.95, gate_bias(0.95, 0.3))
    fac = factor(logs2, rho, loading)
    ours = nll(y - mu, logs2, fac)
    for m in range(raw.shape[0]):
        d = torch.exp(logs2[m]) - fac[m].pow(2).sum(-1)
        cov = torch.diag(d) + fac[m] @ fac[m].T
        dense = -MultivariateNormal(mu[m], covariance_matrix=cov).log_prob(y) / len(y)
        assert torch.allclose(ours[m], dense, atol=1e-10)


def test_marginal_width_is_sigma():
    rank = 4
    raw, _ = random_model(rank=rank)
    _, logs2, rho, loading = unpack(raw, rank, 0.95, 0.0)
    fac = factor(logs2, rho, loading)
    assert (fac.pow(2).sum(-1) < torch.exp(logs2)).all()
    assert torch.allclose(fac.pow(2).sum(-1), torch.exp(logs2) * rho**2)


def test_rank_zero_is_heteroscedastic():
    raw, y = random_model(rank=0)
    mu, logs2, rho, loading = unpack(raw, 0)
    assert rho is None and loading is None
    expected = (0.5 * (y - mu).pow(2) / torch.exp(logs2) + 0.5 * logs2).mean(
        -1
    ) + 0.5 * math.log(2 * math.pi)
    assert torch.allclose(nll(y - mu, logs2), expected)


def test_gate_bias_gives_rho_init():
    _, _, rho, _ = unpack(
        torch.zeros(1, 5, n_outputs(2)), 2, 0.95, gate_bias(0.95, 0.1)
    )
    assert torch.allclose(rho, torch.full_like(rho, 0.1))


def test_conditioning_recovers_latent():
    torch.manual_seed(1)
    n, rank = 20000, 3
    fac = 0.5 * torch.randn(n, rank)
    d = 0.1 * torch.ones(n)
    z = torch.randn(rank)
    residual = fac @ z + d.sqrt() * torch.randn(n)
    zhat, lam = condition_latent(fac, d, residual)
    assert torch.allclose(zhat, z, atol=5 * lam.diagonal().sqrt().max())
    assert torch.allclose(lam, lam.T)
