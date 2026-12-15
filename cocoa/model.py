"""
Predictive model of a stage at any phase-space point, and replicas of the surrogate.

load_predictive(run_dir, stage) evaluates the networks of the stages up to `stage` and returns,
as a function of four-momenta, the same quantities that the stage saves for the data points:
mu [N, M], logs2 [N, M] and factor [N, M, R] or None, in the standardised space
y = (log A - y_mean) / y_std. Stage 6 evaluates the stage it was fitted on.

Replicas draws surrogates from the predictive model of the kernel stage. Replica r is the
function

    y_r(x) = mu_m(x) + sum_a F_a(x) z_ra + sqrt(D(x)) g_r(x) ,   m = r mod M ,

with D = sigma^2 - sum_a F_a^2 and g_r a smooth random function with the kernel of stage 6.
Replica r is the same function in every call, so it can be evaluated on any set of points,
in any order and in pieces.
"""

import os

import numpy as np
import torch

from cocoa import io
from cocoa.data import features
from cocoa.kernel import FourierFeatures, Kernel, replica_draws
from cocoa.likelihood import (
    bound_logs2,
    correlation,
    factor,
    gate_bias,
    n_outputs,
    unpack,
)
from cocoa.nets import EnsembleMLP, predict

DTYPES = {"float32": torch.float32, "float64": torch.float64}


def _load_net(path, n_in, n_out, cfg, members, device):
    saved = torch.load(path, map_location=device)
    net = EnsembleMLP(
        n_in, n_out, cfg["layers"], cfg["units"], members, cfg["activation"]
    ).to(device, DTYPES[cfg["dtype"]])
    net.load_state_dict(saved["state"])
    return net


def load_predictive(run_dir: str, stage: int, device: str = "cpu", chunk: int = 65536):
    """
    Function from four-momenta [N, n, 4] to dict(mu, logs2, factor) of the given stage, as numpy
    float64 arrays with a member axis, mu and logs2 [N, M], factor [N, M, R] or None.
    """
    stage = int(stage)
    if stage == 6:
        stage = Kernel.load(run_dir).base_stage
    prep = io.load_prep(run_dir)
    saved1 = torch.load(
        os.path.join(io.stage_dir(run_dir, 1), "model.pt"), map_location=device
    )
    p, n_in = saved1["config"], saved1["n_in"]
    rank1 = int(p["rank"])
    net1 = _load_net(
        os.path.join(io.stage_dir(run_dir, 1), "model.pt"),
        n_in,
        n_outputs(rank1),
        p,
        int(p["members"]),
        device,
    )
    bias1 = gate_bias(p["rho_max"], p["rho_init"]) if rank1 else 0.0

    def head(stage, name):
        """Config and network of a head, the number of outputs follows from the config."""
        path = os.path.join(io.stage_dir(run_dir, stage), name)
        cfg = torch.load(path, map_location=device)["config"]
        n_out = 1 + int(cfg["rank"]) if stage == 3 else 1
        return cfg, _load_net(path, n_in, n_out, cfg, 1, device)

    def stage1(x):
        mu, logs2, rho, loading = unpack(
            predict(net1, x.to(DTYPES[p["dtype"]]), chunk), rank1, p["rho_max"], bias1
        )
        fac = factor(logs2, rho, loading).transpose(0, 1) if rank1 else None
        return mu.T.double(), logs2.T.double(), None if fac is None else fac.double()

    if stage >= 2:
        h2, net2 = head(2, "sigma.pt")

    def stage2(x):
        mu = stage1(x)[0].mean(1)
        logs2 = bound_logs2(predict(net2, x.to(DTYPES[h2["dtype"]]), chunk)[0, :, 0])
        return mu, logs2, None

    if stage >= 3:
        h3, net3 = head(3, "corr.pt")
        bias3 = gate_bias(h3["rho_max"], h3["rho_init"])

    def stage3(x):
        mu, logs2, _ = stage2(x)
        out = predict(net3, x.to(DTYPES[h3["dtype"]]), chunk)[0]
        rho, loading = correlation(out[:, 0], out[:, 1:], h3["rho_max"], bias3)
        return mu, logs2, factor(logs2, rho, loading)

    if stage >= 4:
        with np.load(os.path.join(io.stage_dir(run_dir, 4), "latent.npz")) as f:
            zhat = torch.as_tensor(f["zhat"], dtype=torch.float64, device=device)
            chol = torch.as_tensor(f["chol"], dtype=torch.float64, device=device)

    def stage4(x):
        mu, logs2, fac = stage3(x)
        fac = fac.double()
        d = torch.exp(logs2.double()) - fac.pow(2).sum(-1)
        new_fac = fac @ chol
        return mu + fac @ zhat, torch.log(d + new_fac.pow(2).sum(-1)), new_fac

    if stage >= 5:
        h5, net5 = head(5, "refit.pt")

    def stage5(x):
        mu, _, fac = stage4(x)
        logs2 = bound_logs2(
            predict(net5, x.to(DTYPES[h5["dtype"]]), chunk)[0, :, 0]
        ).double()
        frac = fac.pow(2).sum(-1) / torch.exp(logs2)
        scale = torch.sqrt(
            torch.clamp(h5["max_corr_fraction"] / frac.clamp_min(1e-300), max=1.0)
        )
        return mu, logs2, fac * scale[:, None]

    fn = {1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5}[stage]

    @torch.no_grad()
    def predictive(momenta: np.ndarray) -> dict:
        x = torch.as_tensor(
            (features(momenta) - prep["x_mean"]) / prep["x_std"],
            dtype=torch.float64,
            device=device,
        )
        mu, logs2, fac = fn(x)
        if mu.ndim == 1:
            mu, logs2 = mu[:, None], logs2[:, None]
            fac = None if fac is None else fac[:, None, :]
        return dict(
            mu=mu.double().cpu().numpy(),
            logs2=logs2.double().cpu().numpy(),
            factor=None if fac is None else fac.double().cpu().numpy(),
        )

    return predictive


class Replicas:
    """
    Replicas of the surrogate from the kernel stage of a run, as functions of four-momenta.

        reps = Replicas(run_dir, seed=0)
        log_a = reps.log_amplitude(momenta, range(100))    # [N, 100]

    n_features: number of random Fourier features, by default the one stored by the stage.
    """

    def __init__(
        self, run_dir: str, seed: int = 0, n_features=None, device: str = "cpu"
    ):
        if not io.stage_done(run_dir, 6):
            raise FileNotFoundError(f"{run_dir} has no kernel stage, run stage 6 first")
        self.kernel = Kernel.load(run_dir)
        self.predictive = load_predictive(run_dir, 6, device)
        prep = io.load_prep(run_dir)
        self.y_mean, self.y_std = prep["y_mean"], prep["y_std"]
        self.seed = int(seed)
        self.features = FourierFeatures(
            self.kernel.dim,
            int(n_features or self.kernel.n_features),
            [self.seed, 2**31 - 1],
        )

    def standardised(self, momenta: np.ndarray, replicas) -> np.ndarray:
        """y_r(x) = (log A_r(x) - y_mean) / y_std, shape [N, len(replicas)]."""
        replicas = np.atleast_1d(np.asarray(replicas, dtype=np.int64))
        pred = self.predictive(momenta)
        mu, s2, fac = pred["mu"], np.exp(pred["logs2"]), pred["factor"]
        members = replicas % mu.shape[1]
        rank = 0 if fac is None else fac.shape[-1]
        w, z = replica_draws(self.seed, replicas, self.features.n, rank)
        y = mu[:, members]
        if fac is not None:
            f = fac[:, members, :]
            y = y + np.einsum("ira,ra->ir", f, z)
            s2 = s2[:, members] - (f**2).sum(-1)
        else:
            s2 = s2[:, members]
        g = self.features.noise(self.kernel.scaled(momenta), w)
        return y + np.sqrt(np.clip(s2, 0.0, None)) * g

    def log_amplitude(self, momenta: np.ndarray, replicas) -> np.ndarray:
        return self.y_std * self.standardised(momenta, replicas) + self.y_mean

    def amplitude(self, momenta: np.ndarray, replicas) -> np.ndarray:
        return np.exp(self.log_amplitude(momenta, replicas))
