"""
Closure test for cocoa/coverage.py on a synthetic run where the truth is drawn from
the predicted correlated distribution. The full variant must reproduce nominal
coverage for sums of any size, the diagonal variant must under-cover large sums.
"""

import json
import os
import subprocess
import sys

import numpy as np


def make_run(path, n_events=20000, n_members=5, rank=4, rho=0.6, seed=1):
    rng = np.random.default_rng(seed)
    mean, std = -14.7, 1.0

    # gg -> yyg-like massless momenta, only used to define observables
    momenta = rng.normal(0.0, 50.0, size=(n_events, 5, 4))
    momenta[..., 0] = np.linalg.norm(momenta[..., 1:], axis=-1)

    centre = rng.normal(0.0, 1.0, n_events)
    sigma = 0.05 * np.exp(0.3 * rng.normal(size=n_events))
    # loadings share a common direction, so correlations build up in sums
    loading = np.eye(rank)[0] + 0.5 * rng.normal(size=(n_events, rank))
    loading /= np.linalg.norm(loading, axis=1, keepdims=True)
    factor = (sigma * rho)[:, None] * loading

    # members share the correlated model, with a small epistemic spread
    mu = centre[:, None] + 0.005 * rng.normal(size=(n_events, n_members))
    sigma2 = np.repeat((sigma**2)[:, None], n_members, axis=1)

    # truth: one draw from the full model of a random member
    m = rng.integers(n_members)
    z = rng.normal(size=rank)
    y_true = (
        mu[:, m]
        + factor @ z
        + np.sqrt(sigma**2 - (factor**2).sum(1)) * rng.normal(size=n_events)
    )

    os.makedirs(path, exist_ok=True)
    np.save(os.path.join(path, "pred_all_raw_test.npy"), mu)
    np.save(os.path.join(path, "sigma2s_all_raw_test.npy"), sigma2)
    np.save(os.path.join(path, "amps_raw_test.npy"), y_true)
    np.save(os.path.join(path, "momenta_test.npy"), momenta)
    np.save(
        os.path.join(path, "correlation_factor_raw_test.npy"),
        np.repeat(factor[:, None, :], n_members, axis=1),
    )
    np.save(os.path.join(path, "means.npy"), np.array([0.0, mean]))
    np.save(os.path.join(path, "stds.npy"), np.array([1.0, std]))


def run_coverage(path, seed):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "cocoa.coverage",
            path,
            "--n_rep",
            "400",
            "--seed",
            str(seed),
        ],
        check=True,
        capture_output=True,
    )
    with open(os.path.join(path, "coverage.json")) as f:
        return json.load(f)


def test_closure(tmp_path):
    # A single truth draw shares one latent z across all sums, so average over
    # several independent synthetic universes.
    full, diag, amp = [], [], []
    for seed in range(8):
        path = str(tmp_path / f"run{seed}")
        make_run(path, seed=seed)
        res = run_coverage(path, seed)
        sub = res["observables"]["relative"]
        full.append([sub["full"]["subsets"][n]["0.683"] for n in ("1", "100", "1000")])
        diag.append(
            [sub["diagonal"]["subsets"][n]["0.683"] for n in ("1", "100", "1000")]
        )
        amp.append(res["amplitude"]["coverage_total"]["0.683"])
    full, diag = np.mean(full, axis=0), np.mean(diag, axis=0)
    assert abs(np.mean(amp) - 0.683) < 0.03, amp
    assert np.all(np.abs(full - 0.683) < 0.15), full
    assert abs(diag[0] - 0.683) < 0.05, diag
    assert diag[-1] < 0.35, diag
