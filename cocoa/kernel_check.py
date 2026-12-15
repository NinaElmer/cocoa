"""
Check of the kernel stage against a pseudo-truth at close phase-space points.

    cocoa-kernel-check results/<run> results/<pseudo_truth_run> [--points 3000] [--centres 100]

The true amplitude is only known at the data points. A surrogate trained on far more data,
the pseudo-truth, stands in for it, and e(x) = y(x) - y_pseudo(x) is the error of the run at any
point x. New points close to test events follow from moves that keep all momenta on shell and
momentum conserving:

    rotation      the final state rotated by an angle about a random axis in the partonic frame
    azimuth       the whole event rotated about the beam axis, all invariants stay the same
    energy share  the energy fractions of the first two final-state particles changed by a
                  relative amount, the orientation of the event kept (three final-state particles)
    s_hat         all momenta scaled by exp(+-step), so log s_hat moves by 2 step
    rapidity      a boost along the beam by +-step in rapidity

Moved points outside the support of the training data are dropped, since neither the run nor the
pseudo-truth is constrained there: a point is kept if its nearest training point in the network
inputs is not further away than for 99% of the test points, and every physical coordinate lies in
its training range.

1. For every move and step, the correlation of t = e / sigma at the test event and at the moved
   point, measured, against the one of the predictive model with the kernel.
2. Sums of e over clouds of n points within a rotation angle of a centre: rms of the sum over
   the square root of its variance, with the diagonal and with the kernel.
3. Replicas: standard deviation of the sum of sqrt(D) g over such clouds, against the exact
   kernel variance.

The results are written to kernel_check.json in the run directory.
"""

import argparse
import json
import os

import numpy as np
import torch

from cocoa import io
from cocoa.data import features, momenta_of_split
from cocoa.kernel import FourierFeatures, Kernel, physical_coordinates
from cocoa.model import load_predictive

CLIP = 4.0


# ------------------------------------------------------------------ moves


def boost_z(p, beta):
    gamma = (1.0 / np.sqrt(1.0 - beta**2))[:, None]
    q = p.copy()
    q[..., 0] = gamma * (p[..., 0] - beta[:, None] * p[..., 3])
    q[..., 3] = gamma * (p[..., 3] - beta[:, None] * p[..., 0])
    return q


def partonic_beta(p):
    return p[:, :2, 3].sum(1) / p[:, :2, 0].sum(1)


def rotate_final_state(p, angle, rng):
    """Final-state momenta rotated by `angle` [N] about a random axis in the partonic frame."""
    beta = partonic_beta(p)
    cm = boost_z(p, beta)
    axis = rng.standard_normal((len(p), 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    v = cm[:, 2:, 1:]
    c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    k = axis[:, None, :]
    cm[:, 2:, 1:] = (
        v * c + np.cross(k, v) * s + k * (v * k).sum(-1, keepdims=True) * (1 - c)
    )
    return boost_z(cm, -beta)


def azimuth(p, step, rng):
    a = step * rng.choice([-1.0, 1.0], len(p))
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    q = p.copy()
    q[..., 1], q[..., 2] = c * p[..., 1] - s * p[..., 2], s * p[..., 1] + c * p[..., 2]
    return q


def scale(p, step, rng):
    return p * np.exp(step * rng.choice([-1.0, 1.0], len(p)))[:, None, None]


def boost(p, step, rng):
    return boost_z(p, np.tanh(step * rng.choice([-1.0, 1.0], len(p))))


def energy_share(p, step, rng):
    """
    Energy fractions x_k = 2 E_k / sqrt(s_hat) of the first two final-state particles changed by
    a relative step in the partonic frame, the third one and the angle between the first two
    follow from momentum conservation. Returns the moved momenta and a mask of valid points.
    """
    beta = partonic_beta(p)
    cm = boost_z(p, beta)
    q = cm[:, 2:]
    rs = q[:, :, 0].sum(1)
    x = 2 * q[:, :, 0] / rs[:, None]
    a = rng.standard_normal((len(p), 2))
    x1, x2 = x[:, 0] * (1 + step * a[:, 0]), x[:, 1] * (1 + step * a[:, 1])
    x3 = 2 - x1 - x2
    cos12 = 1 - 2 * (1 - x3) / (x1 * x2)
    ok = (x1 < 1) & (x2 < 1) & (x3 < 1) & (x3 > 0) & (np.abs(cos12) < 1)
    cos12 = np.clip(cos12, -1, 1)
    e1 = q[:, 0, 1:] / np.linalg.norm(q[:, 0, 1:], axis=1, keepdims=True)
    nrm = np.cross(q[:, 0, 1:], q[:, 1, 1:])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    e2 = np.cross(nrm, e1)
    E1, E2 = x1 * rs / 2, x2 * rs / 2
    p1 = E1[:, None] * e1
    p2 = E2[:, None] * (cos12[:, None] * e1 + np.sqrt(1 - cos12**2)[:, None] * e2)
    p3 = -(p1 + p2)
    new = cm.copy()
    for k, (E, v) in enumerate([(E1, p1), (E2, p2), (np.linalg.norm(p3, axis=1), p3)]):
        new[:, 2 + k, 0], new[:, 2 + k, 1:] = E, v
    return boost_z(new, -beta), ok


def always_valid(move):
    return lambda p, step, rng: (move(p, step, rng), np.ones(len(p), bool))


MOVES = {
    "rotation": (
        always_valid(lambda p, a, rng: rotate_final_state(p, np.full(len(p), a), rng)),
        (0.03, 0.1, 0.2, 0.3),
    ),
    "azimuth": (always_valid(azimuth), (0.1, 0.3, 1.0, 3.0)),
    "energy share": (energy_share, (0.01, 0.03, 0.1, 0.2)),
    "s_hat": (always_valid(scale), (0.03, 0.1, 0.3)),
    "rapidity": (always_valid(boost), (0.03, 0.1, 0.3, 1.0)),
}


# ------------------------------------------------------------------ support


class Support:
    """Points as close to the training data as 99% of the test points, inside the training ranges."""

    def __init__(self, run_dir, test_momenta, rng, max_train=200000, device="cpu"):
        prep = io.load_prep(run_dir)
        self.prep, self.device = prep, device
        train = momenta_of_split(prep, "train")
        if len(train) > max_train:
            train = train[rng.choice(len(train), max_train, replace=False)]
        self.x_train = torch.as_tensor(
            self.inputs(train), dtype=torch.float32, device=device
        )
        coords = physical_coordinates(train)
        self.lo, self.hi = coords.min(0), coords.max(0)
        self.d_max = np.quantile(self.distance(test_momenta), 0.99)

    def inputs(self, momenta):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (features(momenta) - self.prep["x_mean"]) / self.prep["x_std"]

    def distance(self, momenta, chunk=512):
        x = self.inputs(momenta)
        x[~np.isfinite(x)] = 1e3
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        return (
            torch.cat(
                [
                    torch.cdist(x[s : s + chunk], self.x_train).min(1).values
                    for s in range(0, len(x), chunk)
                ]
            )
            .cpu()
            .numpy()
        )

    def __call__(self, momenta):
        with np.errstate(invalid="ignore", divide="ignore"):
            c = physical_coordinates(momenta)
        inside = np.all(np.isfinite(c), axis=1) & np.all(
            (c >= self.lo) & (c <= self.hi), axis=1
        )
        return inside & (self.distance(momenta) <= self.d_max)


# ------------------------------------------------------------------ check


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check the kernel stage of a run against a pseudo-truth"
    )
    parser.add_argument("run_dir")
    parser.add_argument(
        "pseudo_run",
        help="run of a much more accurate surrogate, its stage-1 mean is used",
    )
    parser.add_argument(
        "--points", type=int, default=3000, help="test events that are moved"
    )
    parser.add_argument(
        "--centres", type=int, default=100, help="cloud centres for the sums"
    )
    parser.add_argument("--replicas", type=int, default=500)
    parser.add_argument("--features", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    kernel = Kernel.load(args.run_dir)
    pred = load_predictive(args.run_dir, 6, args.device)
    pseudo_amp = io.load_surrogate(args.pseudo_run, args.device)
    prep = io.load_prep(args.run_dir)

    def evaluate(momenta):
        """e / sigma clipped, sigma, sqrt(D), F [N, R] or None, and the scaled coordinates."""
        p = pred(momenta)
        mu, s2 = p["mu"][:, 0], np.exp(p["logs2"][:, 0])
        fac = None if p["factor"] is None else p["factor"][:, 0]
        d = s2 if fac is None else np.clip(s2 - (fac**2).sum(-1), 0.0, None)
        e = mu - (np.log(pseudo_amp(momenta)) - prep["y_mean"]) / prep["y_std"]
        return dict(
            e=e,
            t=np.clip(e / np.sqrt(s2), -CLIP, CLIP),
            sigma=np.sqrt(s2),
            sd=np.sqrt(d),
            fac=fac,
            u=kernel.scaled(momenta),
        )

    def predicted_corr(a, b):
        """Mean predicted correlation of the normalised errors of pairs (a_k, b_k)."""
        cov = a["sd"] * b["sd"] * Kernel.corr(a["u"], b["u"])
        if a["fac"] is not None:
            cov = cov + (a["fac"] * b["fac"]).sum(-1)
        return float(np.mean(cov / (a["sigma"] * b["sigma"])))

    test = momenta_of_split(prep, "test")
    support = Support(
        args.run_dir,
        test[rng.choice(len(test), min(args.points, len(test)), replace=False)],
        rng,
        device=args.device,
    )
    base = rng.choice(len(test), min(args.points, len(test)), replace=False)
    base = base[support(test[base])]
    ev0 = evaluate(test[base])
    print(
        f"{len(base)} test events moved, pull rms at the test events {np.sqrt(np.mean(ev0['t'] ** 2)):.3f}"
    )

    rows = []
    print("\ncorrelation of e / sigma after a move, inside the support")
    print(
        f"{'direction':13s} {'step':>5s} {'kept':>5s} {'pull':>5s} {'measured':>9s} {'kernel':>8s}"
    )
    for name, (move, steps) in MOVES.items():
        for step in steps:
            moved, ok = move(test[base], step, rng)
            ok &= support(moved)
            a = {k: (v[ok] if v is not None else None) for k, v in ev0.items()}
            b = evaluate(moved[ok])
            row = dict(
                direction=name,
                step=step,
                kept=float(ok.mean()),
                pull_rms=float(np.sqrt(np.mean(b["t"] ** 2))),
                measured=float(np.corrcoef(a["t"], b["t"])[0, 1]),
                kernel=predicted_corr(a, b),
            )
            rows.append(row)
            print(
                f"{name:13s} {step:5.2f} {row['kept']:5.2f} {row['pull_rms']:5.2f} {row['measured']:+9.3f} "
                f"{row['kernel']:+8.3f}",
                flush=True,
            )

    # sums over clouds of close points
    centres = test[rng.choice(len(test), 4 * args.centres, replace=False)]
    centres = centres[support(centres)][: args.centres]
    feats = FourierFeatures(
        kernel.dim, args.features or kernel.n_features, rng.integers(2**62)
    )
    clouds, reps = [], {}
    print(
        "\nsums of e over clouds of n points around a centre: rms of sum / sqrt(variance)"
    )
    print(
        f"{'angle':>6s} {'n':>5s} {'diagonal':>9s} {'kernel':>8s} {'replicas/exact':>15s}"
    )
    for angle in (0.01, 0.1, 0.3):
        for n in (10, 100, 1000):
            pulls_d, pulls_k, ratio = [], [], []
            for centre in centres:
                cloud = rotate_final_state(
                    np.repeat(centre[None], n, axis=0),
                    angle * rng.uniform(0, 1, n),
                    rng,
                )
                cloud = cloud[support(cloud)]
                ev = evaluate(cloud)
                c = Kernel.corr(ev["u"][:, None], ev["u"][None])
                var_k = ev["sd"] @ c @ ev["sd"]
                if ev["fac"] is not None:
                    var_k += (ev["fac"].sum(0) ** 2).sum()
                pulls_d.append(ev["e"].sum() / np.sqrt((ev["sigma"] ** 2).sum()))
                pulls_k.append(ev["e"].sum() / np.sqrt(var_k))
                if n == 1000 and angle == 0.1:
                    g = feats.noise(
                        ev["u"], rng.standard_normal((feats.n, args.replicas))
                    )
                    ratio.append(
                        (ev["sd"] @ g).std() / np.sqrt(ev["sd"] @ c @ ev["sd"])
                    )
            row = dict(
                angle=angle,
                n=n,
                diagonal=float(np.sqrt(np.mean(np.square(pulls_d)))),
                kernel=float(np.sqrt(np.mean(np.square(pulls_k)))),
            )
            clouds.append(row)
            extra = f"{np.median(ratio):15.3f}" if ratio else ""
            print(
                f"{angle:6.2f} {n:5d} {row['diagonal']:9.2f} {row['kernel']:8.2f} {extra}",
                flush=True,
            )
            if ratio:
                reps = dict(
                    angle=angle,
                    n=n,
                    median=float(np.median(ratio)),
                    min=float(np.min(ratio)),
                    max=float(np.max(ratio)),
                    replicas=args.replicas,
                    features=feats.n,
                )

    out = dict(
        run_dir=os.path.abspath(args.run_dir),
        pseudo_run=os.path.abspath(args.pseudo_run),
        base_stage=kernel.base_stage,
        lengths=kernel.physical_lengths().tolist(),
        moves=rows,
        clouds=clouds,
        replicas=reps,
    )
    with open(os.path.join(args.run_dir, "kernel_check.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwritten to {os.path.join(args.run_dir, 'kernel_check.json')}")


if __name__ == "__main__":
    main()
