"""Cost of collective residual patterns under the correlated loss, relative to the heteroscedastic loss.

For the stage-1 surrogate of each run, on random batches of test points, with
Sigma_ij = delta_ij D_i + sum_a F_ia F_ja and G_ab = sum_i F_ia F_ib / D_i:

    pattern  residuals r_i = sum_a F_ia z_a with z_a ~ N(0, 1), Eq. (collective_cost),
             E[r Sigma^-1 r] / E[sum_i r_i^2 / sigma_i^2] = tr[G (1 + G)^-1] / sum_ia F_ia^2 / sigma_i^2,
             where tr[G (1 + G)^-1] = R - tr M^-1 with M = 1 + G of Eq. (capacitance)
    shift    common shift of the batch, Eq. (offset_ratio) for general sigma, rho and u,
             sum_ij (Sigma^-1)_ij / sum_i 1 / sigma_i^2

Both equal 1 / (1 - rho^2 + B rho^2) for rank 1 with equal sigma, rho and u_i1 = 1, Eq. (offset_ratio).
The heteroscedastic surrogate has no factor and the ratio 1 by construction.
The script also prints the median rho of the trained surrogate.

Usage, from the repository root, with the runs of configs/paper.yaml in results/ (with several
seeds per rank, a summary over the runs follows):
    python paper/curvature.py results/*_r128_s?
"""

import os
import sys

import numpy as np

from cocoa import io

BATCH = 1024  # batch size of the surrogate training


def ratios(sigma2, F):
    """Pattern and shift ratio of one batch, with the Woodbury identity."""
    D = sigma2 - (F**2).sum(1)
    FD = F / D[:, None]
    G = FD.T @ F
    g = np.linalg.eigvalsh(G)
    pattern = (g / (1 + g)).sum() / (F**2 / sigma2[:, None]).sum()
    v = FD.sum(0)
    shift = ((1 / D).sum() - v @ np.linalg.solve(np.eye(len(G)) + G, v)) / (
        1 / sigma2
    ).sum()
    return pattern, shift


def run_ratios(run_dir, n_batch=200, seed=0):
    if not os.path.exists(os.path.join(io.stage_dir(run_dir, 1), "test.npz")):
        return "no stage1/test.npz"  # e.g. a refit run, copied without stages 1-4
    out = io.load_stage(run_dir, 1, "test")
    if "rho" not in out:
        return None  # heteroscedastic loss
    if "loading" not in out:
        return "stage1/test.npz has no loadings"  # not in predictor.save_loadings
    F = io.member_factor(out)
    sigma2 = np.exp(out["logs2"].astype(np.float64))
    if sigma2.ndim == 1:
        sigma2, F = sigma2[:, None], F[:, None, :]
    rng = np.random.default_rng(seed)
    r = np.array(
        [
            ratios(sigma2[idx, m], F[idx, m])
            for m in range(sigma2.shape[1])
            for idx in (
                rng.choice(len(sigma2), min(BATCH, len(sigma2)), replace=False)
                for _ in range(n_batch)
            )
        ]
    )
    rho = np.sqrt((F**2).sum(-1) / sigma2)
    return F.shape[-1], np.median(rho), r.mean(0), r.std(0)


if __name__ == "__main__":
    print(f"{'run':<40} {'R':>4} {'median rho':>11} {'pattern':>17} {'shift':>17}")
    by_rank = {}
    for run_dir in sys.argv[1:]:
        res = run_ratios(run_dir)
        name = run_dir.rstrip("/").split("/")[-1]
        if res is None:
            print(f"{name:<40} {0:>4} {'-':>11} {'1 (het)':>17} {'1 (het)':>17}")
            continue
        if isinstance(res, str):
            print(f"{name:<40} skipped, {res}")
            continue
        R, rho, mean, std = res
        cols = " ".join(f"{m:>8.4f} ± {s:<6.4f}" for m, s in zip(mean, std))
        print(f"{name:<40} {R:>4} {rho:>11.3f} {cols}")
        by_rank.setdefault(R, []).append([rho, *mean])

    # mean and standard deviation over the runs of each rank, for several seeds per rank
    if any(len(v) > 1 for v in by_rank.values()):
        print(
            f"\n{'mean ± std over runs':<35} {'R':>4} {'n':>3} {'median rho':>15} {'pattern':>17} {'shift':>17}"
        )
        for R in sorted(by_rank):
            v = np.array(by_rank[R])
            sd = v.std(0, ddof=1) if len(v) > 1 else np.zeros(3)
            cols = " ".join(f"{m:>8.4f} ± {s:<6.4f}" for m, s in zip(v.mean(0), sd))
            print(f"{'':<35} {R:>4} {len(v):>3} {cols}")
