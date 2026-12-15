"""
Layout of a run directory and loading of its outputs.

    run_dir/
      params.yaml           runcard of the run, with all defaults filled in
      preprocessing.npz     input and target standardisation, data file, split boundaries
      targets.npz           standardised log-amplitudes y of every split
      stage1/               surrogate: model.pt, history.csv, config.yaml, {train,valid,test}.npz
      stage2/               width network: sigma.pt, ...
      stage3/               correlation network: corr.pt, restarts.csv, ...
      stage4/               conditioning: latent.npz with zhat, Lambda and its Cholesky factor
      stage5/               width refit: refit.pt, ...
      stage6/               kernel: kernel.npz with the lengths and the coordinate standardisation,
                            kernel.csv with the lengths in physical units

The paper groups the stages into four steps, PAPER_STEPS below: step 1 is stage 1, step 2 is
stage 2, step 3 (conditioning) is stages 3 to 5, and step 4 (local correlations) is stage 6.

Every {split}.npz holds the predictive model of that stage on the split, in the
standardised log-amplitude space y = (log A - y_mean) / y_std:

    stage 1     mu [N, M], logs2 [N, M], rho [N, M] and loading [N, M, R] for R > 0
                (loadings only for the splits in predictor.save_loadings)
    stage 2     mu [N], logs2 [N]
    stages 3-5  mu [N], logs2 [N], factor [N, R] (stage 3 also rho [N])
    stage 6     mu [N], logs2 [N] and factor [N, R] if any, those of the stage it was fitted on

with mu the mean, logs2 = log sigma^2 the marginal variance and factor F_ia the
correlated part, so that the covariance is delta_ij (sigma_i^2 - sum_a F_ia^2) + sum_a F_ia F_ja.
Amplitudes follow from A = exp(y_std * y + y_mean). In stage 6 the independent part
delta_ij (sigma_i^2 - sum_a F_ia^2) becomes sqrt(D_i) c_ij sqrt(D_j) with the kernel c_ij.
"""

import os

import numpy as np

from cocoa.data import momenta_of_split

STAGE_NAMES = {
    1: "surrogate",
    2: "width",
    3: "correlations",
    4: "conditioning",
    5: "width refit",
    6: "kernel",
}
# step of the paper that each stage belongs to: 1 surrogate, 2 width, 3 conditioning, 4 local correlations
PAPER_STEPS = {1: 1, 2: 2, 3: 3, 4: 3, 5: 3, 6: 4}


def stage_dir(run_dir: str, stage: int) -> str:
    return os.path.join(run_dir, f"stage{stage}")


def stage_done(run_dir: str, stage: int) -> bool:
    d = stage_dir(run_dir, stage)
    return all(
        os.path.exists(os.path.join(d, f"{s}.npz")) for s in ("train", "valid", "test")
    )


def latest_stage(run_dir: str) -> int:
    done = [s for s in range(1, 7) if stage_done(run_dir, s)]
    if not done:
        raise FileNotFoundError(f"no finished stage in {run_dir}")
    return done[-1]


def save_split(run_dir: str, stage: int, split: str, **arrays):
    d = stage_dir(run_dir, stage)
    os.makedirs(d, exist_ok=True)
    arrays = {k: np.asarray(v) for k, v in arrays.items() if v is not None}
    np.savez(os.path.join(d, f"{split}.npz"), **arrays)


def load_stage(run_dir: str, stage: int, split: str) -> dict:
    with np.load(os.path.join(stage_dir(run_dir, stage), f"{split}.npz")) as f:
        return {k: f[k] for k in f.files}


def load_prep(run_dir: str) -> dict:
    with np.load(os.path.join(run_dir, "preprocessing.npz"), allow_pickle=False) as f:
        prep = {k: f[k] for k in f.files}
    for k in ("y_mean", "y_std", "n_events"):
        prep[k] = prep[k].item()
    prep["data_file"] = str(prep["data_file"])
    for s in ("train", "valid", "test"):
        prep[f"{s}_start"], prep[f"{s}_stop"] = int(prep[f"{s}_start"]), int(
            prep[f"{s}_stop"]
        )
    return prep


def save_prep(run_dir: str, prep: dict):
    np.savez(
        os.path.join(run_dir, "preprocessing.npz"),
        **{k: np.asarray(v) for k, v in prep.items()},
    )


def load_targets(run_dir: str, split: str) -> np.ndarray:
    with np.load(os.path.join(run_dir, "targets.npz")) as f:
        return f[split]


def member_factor(out: dict):
    """Factor F_ima = sigma_im rho_im u_ima of the stage-1 members, if the loadings were saved."""
    if "factor" in out:
        return out["factor"]
    if "loading" not in out:
        return None
    sigma = np.exp(0.5 * out["logs2"].astype(np.float64))
    return (sigma * out["rho"])[..., None] * out["loading"].astype(np.float64)


def load_run(
    run_dir: str, stage=None, split: str = "test", data_file=None, momenta=True
) -> dict:
    """
    Predictive model of one stage on one split, in the layout used by cocoa.coverage:
    mu and sigma2 [N, M], factor [N, M, R] or None, y_true [N], the four-momenta and the
    target standardisation (mean, std). Stages 2-6 have M = 1. For stage 6, kernel is the
    cocoa.kernel.Kernel of the run, otherwise None.
    """
    stage = latest_stage(run_dir) if stage is None else int(stage)
    out = load_stage(run_dir, stage, split)
    prep = load_prep(run_dir)
    mu = out["mu"].astype(np.float64)
    logs2 = out["logs2"].astype(np.float64)
    fac = member_factor(out)
    if mu.ndim == 1:
        mu, logs2 = mu[:, None], logs2[:, None]
        fac = None if fac is None else fac[:, None, :]
    return dict(
        stage=stage,
        mu=mu,
        sigma2=np.exp(logs2),
        factor=None if fac is None else fac.astype(np.float64),
        nu=None,
        y_true=load_targets(run_dir, split).astype(np.float64),
        momenta=momenta_of_split(prep, split, data_file) if momenta else None,
        mean=prep["y_mean"],
        std=prep["y_std"],
        kernel=_kernel(run_dir) if stage == 6 else None,
    )


def _kernel(run_dir: str):
    from cocoa.kernel import Kernel

    return Kernel.load(run_dir)


def load_surrogate(run_dir: str, device: str = "cpu", chunk: int = 65536):
    """
    The trained surrogate of stage 1 as a function from four-momenta [N, 5, 4] to the
    amplitudes exp(y_std mu + y_mean) [N] of its mean log-amplitude mu, the median A_0 of the
    paper. Only the mean column of the last layer is evaluated, and an ensemble returns the
    member average of log A.
    """
    import torch

    from cocoa.data import features
    from cocoa.likelihood import n_outputs
    from cocoa.nets import EnsembleMLP, predict

    saved = torch.load(
        os.path.join(stage_dir(run_dir, 1), "model.pt"), map_location=device
    )
    p = saved["config"]
    dtype = torch.float64 if p["dtype"] == "float64" else torch.float32
    net = EnsembleMLP(
        saved["n_in"],
        n_outputs(p["rank"]),
        p["layers"],
        p["units"],
        p["members"],
        p["activation"],
    ).to(device, dtype)
    net.load_state_dict(saved["state"])
    prep = load_prep(run_dir)

    def amplitude(momenta: np.ndarray) -> np.ndarray:
        x = (features(momenta) - prep["x_mean"]) / prep["x_std"]
        x = torch.as_tensor(x, dtype=dtype, device=device)
        mu = predict(net, x, chunk, outputs=1)[..., 0].mean(0).double().cpu().numpy()
        return np.exp(mu * prep["y_std"] + prep["y_mean"])

    return amplitude
