"""Effective number of points n_eff of the random disjoint sums of the coverage test, Eq. (n_eff) of the paper.

For each run (last finished stage, 6 for the runs of configs/paper.yaml):
    v_i    = c_i^2 Var(A_i) with Var(A_i) = A_NN^2 (e^{w^2} - 1), A_NN = A_0 e^{w^2/2}, w = s_train sigma_ell,
             for the relative weights c_i = 1/A_0 (as in cocoa-coverage) and for flat weights c_i = 1
    sets   the disjoint random subsets of cocoa-coverage (subset_sets with a generator seeded like --seed 0)
    n_eff  = (sum_i v_i)^2 / sum_i v_i^2 per sum
Prints the median and the central 68% of n_eff over the sums of each size, per run and over the runs.

Usage, from the repository root, with the runs of configs/paper.yaml in results/:
    python paper/neff.py results/*_r128_s?
"""

import os
import sys

import numpy as np

from cocoa.coverage import load_run, subset_sets

SIZES = (100, 1000, 10000)
SEED = 0  # cocoa-coverage --seed default; the first run of an invocation gets exactly these sets


def neff_per_sum(v, sets):
    return np.array([v[s].sum() ** 2 / (v[s] ** 2).sum() for s in sets])


def run_neff(run_dir):
    run = load_run(run_dir)
    w2 = run["std"] ** 2 * (run["sigma2"].mean(axis=1) + run["mu"].var(axis=1))
    a0 = np.exp(run["std"] * run["mu"].mean(axis=1) + run["mean"])
    var_a = a0**2 * np.exp(w2) * np.expm1(w2)
    v = {"relative": var_a / a0**2, "flat": var_a}
    sets, sizes = subset_sets(len(a0), np.random.default_rng(SEED))
    return {
        wname: {
            n: neff_per_sum(vw, [s for s, m in zip(sets, sizes) if m == n])
            for n in SIZES
        }
        for wname, vw in v.items()
    }


def fmt(x):
    if len(x) == 0:
        return f"{'-':>24s}"  # no sum of this size in a small test split
    lo, med, hi = np.quantile(x, [0.16, 0.5, 0.84])
    return f"{med:6.2f} [{lo:5.2f}, {hi:6.2f}] ({len(x):3d})"


def main():
    runs = sys.argv[1:]
    res = {d: run_neff(d) for d in runs}
    head = "".join(f"   n={n:<23d}" for n in SIZES)
    for wname in ("relative", "flat"):
        print(
            f"\n{wname} weights: median n_eff [central 68%] (number of sums)\n{'run':42s}{head}"
        )
        for d in runs:
            print(
                f"{os.path.basename(os.path.normpath(d))[:40]:42s}"
                + "".join(f"   {fmt(res[d][wname][n])}" for n in SIZES)
            )
        meds = {
            n: [
                np.median(res[d][wname][n]) if len(res[d][wname][n]) else np.nan
                for d in runs
            ]
            for n in SIZES
        }
        print(
            f"{'range of the medians over the runs':42s}"
            + "".join(f"   {min(meds[n]):6.2f} to {max(meds[n]):<12.2f}" for n in SIZES)
        )
        pooled = {n: np.concatenate([res[d][wname][n] for d in runs]) for n in SIZES}
        print(
            f"{'all sums pooled':42s}" + "".join(f"   {fmt(pooled[n])}" for n in SIZES)
        )


if __name__ == "__main__":
    main()
