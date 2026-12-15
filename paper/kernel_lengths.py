"""Fitted kernel lengths per coordinate, and the number n_xi of correlated neighbours.

For each run with a stage 6, from stage6/kernel.npz and the test split:
    lengths   xi_k of the 13 kernel coordinates, standardised (comparable between coordinates)
              and in the coordinates' own units (logarithms of the invariant ratios, log s_hat,
              rapidity, cos and sin of the azimuth)
    n_xi      sum_{j != i} K(x_i, x_j) over all test points j, for random test points i, plain as in
              Eq. (two_scales_sum), and weighted with D_i as in the stage-6 log, where it is the relative
              growth of the independent variance of the sum over all test points.
              A sample of N events with the same distribution has n_xi N / N_test.
Then mean ± std over the runs of each rank.

These are the correlation lengths of the paper, in their own units, the number n_xi of other test
points within a correlation length and the growth of the variance of the sum over all test points.

Usage, from the repository root, with the runs of configs/paper.yaml in results/:
    python paper/kernel_lengths.py results/*_r0_s? results/*_r128_s?
"""

import os
import re
import sys

import numpy as np
import torch

from cocoa import io
from cocoa.data import momenta_of_split
from cocoa.kernel import Kernel, coordinate_names, variance_growth

N_ROWS = 2000  # random test points for n_xi
SAMPLES = (1e6, 1e8)  # sample sizes for the scaled n_xi


def plain_nxi(v, rng, chunk=128):
    """Mean over random rows i of sum_{j != i} exp(-|v_i - v_j|^2 / 2)."""
    rows = rng.choice(len(v), min(N_ROWS, len(v)), replace=False)
    x = torch.as_tensor(v)
    total = 0.0
    for s in range(0, len(rows), chunk):
        r = torch.as_tensor(rows[s : s + chunk])
        total += float((torch.exp(-0.5 * torch.cdist(x[r], x) ** 2).sum(1) - 1.0).sum())
    return total / len(rows)


def run_stats(run_dir, seed=0):
    kern = Kernel.load(run_dir)
    v = kern.scaled(momenta_of_split(io.load_prep(run_dir), "test"))
    out = io.load_stage(run_dir, 6, "test")
    d = np.exp(out["logs2"].astype(np.float64).reshape(-1))
    if "factor" in out:
        d = d - (out["factor"].astype(np.float64).reshape(len(d), -1) ** 2).sum(1)
    sd = np.sqrt(np.clip(d, 0.0, None))
    rng = np.random.default_rng(seed)
    return dict(
        std=kern.lengths,
        phys=kern.physical_lengths(),
        n=len(v),
        plain=plain_nxi(v, rng),
        weighted=variance_growth(v, sd, N_ROWS, rng),
    )


def pm(x, ddof=1):
    x = np.asarray(x)
    sd = x.std(0, ddof=ddof) if len(x) > 1 else np.zeros_like(x[0])
    return x.mean(0), sd


if __name__ == "__main__":
    names = coordinate_names(5)
    groups = {}
    print(f"{'run':<40} {'R':>4} {'N_test':>7} {'n_xi':>10} {'n_xi (D-weighted)':>18}")
    for run_dir in sys.argv[1:]:
        name = run_dir.rstrip("/").split("/")[-1]
        if not os.path.exists(os.path.join(run_dir, "stage6", "kernel.npz")):
            print(f"{name:<40} skipped, no stage6/kernel.npz")
            continue
        m = re.search(r"_r(\d+)_s\d+$", name)
        rank = int(m.group(1)) if m else name
        st = run_stats(run_dir)
        groups.setdefault(rank, []).append(st)
        print(
            f"{name:<40} {str(rank):>4} {st['n']:>7} {st['plain']:>10.4f} {st['weighted']:>18.4f}"
        )

    for rank, runs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        s_m, s_s = pm([r["std"] for r in runs])
        p_m, p_s = pm([r["phys"] for r in runs])
        print(f"\nR = {rank}, {len(runs)} runs: lengths, mean ± std over the runs")
        print(f"{'coordinate':<16} {'standardised':>17} {'own units':>17}")
        for k in np.argsort(s_m):
            print(
                f"{names[k]:<16} {s_m[k]:>8.3f} ± {s_s[k]:<6.3f} {p_m[k]:>8.3f} ± {p_s[k]:<6.3f}"
            )
        n_test = np.mean([r["n"] for r in runs])
        for key, label in (("plain", "n_xi"), ("weighted", "n_xi, D-weighted")):
            v_m, v_s = pm([r[key] for r in runs])
            scaled = ", ".join(
                f"{v_m * n / n_test:.3g} for N = {n:.0e}" for n in SAMPLES
            )
            print(
                f"{label:<17} {v_m:.4f} ± {v_s:.4f} on the {n_test:.0f} test points, {scaled}"
            )
