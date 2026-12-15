"""
The stages of CoCoA. Every stage reads the outputs of the previous one from the
run directory and writes its own, so stages can be run together or one at a time.
The paper describes the method in four steps. The code splits its step 3 into three
stages, so that each of them can be run and checked on its own:

    stage                paper step
    1  surrogate         1  single MLP or ensemble, trained with the correlated loss of rank R
                            (R = 0 is the heteroscedastic loss)
    2  width             2  width network on the residuals of the trained surrogate, the member
                            average for an ensemble
    3  correlations      3  correlation network with the correlated loss, mean and width fixed
    4  conditioning      3  Gaussian posterior of the shared latent vector from the training
                            residuals, added to the prediction, no trainable parameters
    5  width refit       3  new width network on the corrected residuals
    6  kernel            4  local correlations of the independent part, a Gaussian kernel in
                            physical coordinates whose lengths are fitted on pairs of close training
                            points, on top of the last finished stage (see cocoa.kernel)

All fits use the training split. The validation split only selects the best epoch and,
in stage 3, the best restart.

With held-out training rows (data.head_fraction > 0), the stages that shape the prediction,
1 to 4, use the fit rows of the surrogate, and the stages that set the quoted uncertainty,
5 and 6, use the held-out rows, whose residuals the prediction has not seen. Stages 1 to 3
then also save their outputs on the fit rows, as the split "fit".
"""

import csv
import os

import numpy as np
import torch

from cocoa import io
from cocoa.data import N_PARTICLES, momenta_of_split
from cocoa.kernel import (
    Kernel,
    coordinate_names,
    fit_metric,
    neighbour_pairs,
    pair_score,
    pair_terms,
    physical_coordinates,
    variance_growth,
)
from cocoa.likelihood import (
    bound_logs2,
    condition_latent,
    correlation,
    factor,
    gate_bias,
    n_outputs,
    nll,
    unpack,
)
from cocoa.nets import EnsembleMLP, predict
from cocoa.training import fit

DTYPES = {"float32": torch.float32, "float64": torch.float64}
SPLITS = ("train", "valid", "test")


class Context:
    """Configuration, run directory, device and the data splits of one run."""

    def __init__(self, cfg: dict, run_dir: str, device: str, splits: dict):
        self.cfg, self.run_dir, self.device, self.splits = cfg, run_dir, device, splits
        self.n_in = splits["train"]["x"].shape[1]
        self.held_out = "fit" in splits and splits["fit"] is not splits["train"]

    def fit_name(self, stage: int) -> str:
        """Split a stage is fitted on, the fit rows for stages 1-4 if training rows are held out."""
        return "fit" if self.held_out and stage <= 4 else "train"

    def names(self, stage: int) -> tuple:
        """Splits a stage saves, with the fit rows where a later stage of 2-4 is fitted on them."""
        return ("fit", *SPLITS) if self.held_out and stage <= 3 else SPLITS

    def tensors(self, dtype, names=SPLITS, **extra):
        """Splits on the device as x, y and the given per-split numpy arrays."""
        out = {}
        for name in names:
            d = dict(x=self.splits[name]["x"], y=self.splits[name]["y"])
            d.update({k: v[name] for k, v in extra.items()})
            out[name] = {
                k: torch.as_tensor(np.asarray(v), dtype=dtype, device=self.device)
                for k, v in d.items()
            }
        return out

    def stage_dir(self, stage: int) -> str:
        d = io.stage_dir(self.run_dir, stage)
        os.makedirs(d, exist_ok=True)
        return d

    def previous(self, stage: int, keys, names=SPLITS) -> dict:
        """Arrays of the previous stage, as {key: {split: array}}."""
        if not io.stage_done(self.run_dir, stage):
            raise FileNotFoundError(
                f"stage {stage} has no outputs in {self.run_dir}, run it first"
            )
        outs = {s: io.load_stage(self.run_dir, stage, s) for s in names}
        return {k: {s: outs[s][k] for s in names} for k in keys}


def head_net(ctx: Context, n_out: int):
    h = ctx.cfg["heads"]
    return EnsembleMLP(ctx.n_in, n_out, h["layers"], h["units"], 1, h["activation"]).to(
        ctx.device, DTYPES[h["dtype"]]
    )


def fit_head(ctx: Context, net, loss_fn, data, label, history_file, train="train"):
    h = ctx.cfg["heads"]
    return fit(
        net,
        loss_fn,
        data[train],
        data["valid"],
        h["epochs"],
        h["batch_size"],
        h["lr"],
        h["weight_decay"],
        h["eps"],
        h["val_interval"],
        label,
        ctx.cfg["log_every"],
        history_file,
        clip=h.get("clip"),
        pct_start=h.get("pct_start", 0.3),
    )


def width_head(ctx: Context, data: dict, label: str, stage: int):
    """Width network trained on the residuals y - mu with the heteroscedastic loss."""
    train = ctx.fit_name(stage)
    net = head_net(ctx, 1)
    res2 = (data[train]["y"] - data[train]["mu"]).pow(2).mean()
    # start from a constant width that matches the residuals
    torch.nn.init.zeros_(net.last.weight)
    torch.nn.init.constant_(net.last.bias, float(torch.log(res2)))

    def loss_fn(net, b):
        logs2 = bound_logs2(net(b["x"])[0, :, 0])
        return nll(b["y"] - b["mu"], logs2)

    fit_head(
        ctx,
        net,
        loss_fn,
        data,
        label,
        os.path.join(ctx.stage_dir(stage), "history.csv"),
        train,
    )
    logs2 = {s: bound_logs2(predict(net, data[s]["x"])[0, :, 0]) for s in data}
    return net, logs2


# ------------------------------------------------------------------ stage 1


def stage1(ctx: Context):
    p = ctx.cfg["predictor"]
    rank, members = int(p["rank"]), int(p["members"])
    dtype = DTYPES[p["dtype"]]
    data = ctx.tensors(dtype, names=ctx.names(1))
    bias = gate_bias(p["rho_max"], p["rho_init"]) if rank else 0.0
    net = EnsembleMLP(
        ctx.n_in, n_outputs(rank), p["layers"], p["units"], members, p["activation"]
    ).to(ctx.device, dtype)
    print(
        f"INFO: stage 1, {members} member(s), {p['layers']} x {p['units']}, rank {rank}, "
        f"{sum(t.numel() for t in net.parameters())} parameters",
        flush=True,
    )

    # The correlated loss hardly trains errors of mu along the loadings F_ia, their gradient
    # is suppressed by about B rho^2 / (1 - rho^2). An error that is still there when the
    # correlations form, like a global offset, then stays. With a warm-up, mu first learns
    # with rho = 0, the heteroscedastic loss, and rho is then ramped up linearly. Validation
    # always uses the full correlations, so the best epoch is chosen after the warm-up.
    warmup = int(p.get("corr_warmup", 0))
    state = {"scale": 1.0}

    def on_epoch(epoch):
        state["scale"] = (
            min(1.0, max(0.0, (epoch - warmup) / warmup)) if warmup else 1.0
        )

    def loss_fn(net, b):
        mu, logs2, rho, loading = unpack(net(b["x"]), rank, p["rho_max"], bias)
        if rank and net.training:
            rho = rho * state["scale"]
        fac = factor(logs2, rho, loading) if rank else None
        # members are independent, their losses add up
        return nll(b["y"] - mu, logs2, fac).sum()

    out_dir = ctx.stage_dir(1)
    # the surrogate trains on the fit rows, which are the training split unless some are held out
    fit(
        net,
        loss_fn,
        data[ctx.fit_name(1)],
        data["valid"],
        p["epochs"],
        p["batch_size"],
        p["lr"],
        p["weight_decay"],
        p["eps"],
        p["val_interval"],
        "surrogate",
        ctx.cfg["log_every"],
        os.path.join(out_dir, "history.csv"),
        on_epoch=on_epoch,
        clip=p.get("clip"),
        pct_start=p.get("pct_start", 0.3),
    )
    torch.save(
        dict(state=net.state_dict(), n_in=ctx.n_in, config=p),
        os.path.join(out_dir, "model.pt"),
    )
    save_surrogate(ctx, net, p, data)


def save_surrogate(ctx: Context, net, p: dict, data: dict):
    """Outputs of the stage-1 surrogate on the given splits."""
    rank = int(p["rank"])
    bias = gate_bias(p["rho_max"], p["rho_init"]) if rank else 0.0
    for s in data:
        mu, logs2, rho, loading = unpack(
            predict(net, data[s]["x"]), rank, p["rho_max"], bias
        )
        arrays = dict(mu=mu.T, logs2=logs2.T)
        if rank:
            arrays["rho"] = rho.T
            if s in p["save_loadings"]:
                arrays["loading"] = loading.transpose(0, 1).float()
        io.save_split(
            ctx.run_dir, 1, s, **{k: v.cpu().numpy() for k, v in arrays.items()}
        )


def surrogate_on_fit_rows(ctx: Context):
    """
    Outputs of the stage-1 surrogate on the fit rows, from its saved weights, for runs whose
    stage 1 did not save them.
    """
    if not ctx.held_out or os.path.exists(
        os.path.join(io.stage_dir(ctx.run_dir, 1), "fit.npz")
    ):
        return
    saved = torch.load(
        os.path.join(io.stage_dir(ctx.run_dir, 1), "model.pt"),
        map_location=ctx.device,
        weights_only=False,
    )
    p = saved["config"]
    net = EnsembleMLP(
        saved["n_in"],
        n_outputs(int(p["rank"])),
        p["layers"],
        p["units"],
        int(p["members"]),
        p["activation"],
    ).to(ctx.device, DTYPES[p["dtype"]])
    net.load_state_dict(saved["state"])
    net.eval()
    print(
        "INFO: stage 1 outputs on the fit rows evaluated from the saved surrogate",
        flush=True,
    )
    save_surrogate(ctx, net, p, ctx.tensors(DTYPES[p["dtype"]], names=("fit",)))


# ------------------------------------------------------------------ stage 2


def stage2(ctx: Context):
    h = ctx.cfg["heads"]
    surrogate_on_fit_rows(ctx)
    names = ctx.names(2)
    prev = ctx.previous(1, ["mu"], names)
    mu = {s: prev["mu"][s].astype(np.float64).mean(axis=1) for s in names}
    data = ctx.tensors(DTYPES[h["dtype"]], names=names, mu=mu)
    net, logs2 = width_head(ctx, data, "width", 2)
    torch.save(
        dict(state=net.state_dict(), config=h),
        os.path.join(ctx.stage_dir(2), "sigma.pt"),
    )
    for s in names:
        io.save_split(ctx.run_dir, 2, s, mu=mu[s], logs2=logs2[s].cpu().numpy())


# ------------------------------------------------------------------ stage 3


def stage3(ctx: Context):
    h = ctx.cfg["heads"]
    rank = int(h["rank"])
    if rank == 0:
        raise ValueError("stage 3 needs heads.rank > 0")
    names = ctx.names(3)
    prev = ctx.previous(2, ["mu", "logs2"], names)
    data = ctx.tensors(
        DTYPES[h["dtype"]], names=names, mu=prev["mu"], logs2=prev["logs2"]
    )
    bias = gate_bias(h["rho_max"], h["rho_init"])

    def corr_factor(net, b):
        out = net(b["x"])[0]
        rho, loading = correlation(out[:, 0], out[:, 1:], h["rho_max"], bias)
        return rho, factor(b["logs2"], rho, loading)

    def loss_fn(net, b):
        return nll(b["y"] - b["mu"], b["logs2"], corr_factor(net, b)[1])

    out_dir = ctx.stage_dir(3)
    best_net, best_val, rows = None, np.inf, []
    # at rho ~ 0 the gradient for the loadings vanishes, restarts escape this plateau
    for restart in range(max(1, int(h["corr_restarts"]))):
        torch.manual_seed(int(ctx.cfg["seed"]) + 1000 * (restart + 1))
        net = head_net(ctx, 1 + rank)
        val = fit_head(
            ctx,
            net,
            loss_fn,
            data,
            f"correlations {restart}",
            os.path.join(out_dir, f"history_{restart}.csv"),
            ctx.fit_name(3),
        )
        rows.append(dict(restart=restart, valid_loss=val))
        print(
            f"INFO: stage 3 restart {restart}, best validation loss {val:+.6f}",
            flush=True,
        )
        if val < best_val:
            best_net, best_val = net, val
    with open(os.path.join(out_dir, "restarts.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["restart", "valid_loss"])
        writer.writeheader()
        writer.writerows(rows)
    torch.save(
        dict(state=best_net.state_dict(), config=h), os.path.join(out_dir, "corr.pt")
    )

    with torch.no_grad():
        for s in names:
            chunks = [
                corr_factor(best_net, {k: v[i : i + 65536] for k, v in data[s].items()})
                for i in range(0, len(data[s]["y"]), 65536)
            ]
            rho = torch.cat([c[0] for c in chunks]).cpu().numpy()
            fac = torch.cat([c[1] for c in chunks]).float().cpu().numpy()
            io.save_split(
                ctx.run_dir,
                3,
                s,
                mu=prev["mu"][s],
                logs2=prev["logs2"][s],
                rho=rho,
                factor=fac,
            )
            if s == "test":
                print(
                    f"INFO: stage 3, median rho on test {np.median(rho):.3f}",
                    flush=True,
                )


# ------------------------------------------------------------------ stage 4


def stage4(ctx: Context):
    train = ctx.fit_name(4)
    prev = ctx.previous(
        3, ["mu", "logs2", "factor"], tuple(dict.fromkeys((train, *SPLITS)))
    )
    dev = ctx.device

    def t(a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float64, device=dev)

    fac, s2 = t(prev["factor"][train]), torch.exp(t(prev["logs2"][train]))
    d = s2 - fac.pow(2).sum(-1)
    residual = t(ctx.splits[train]["y"]) - t(prev["mu"][train])
    zhat, lam = condition_latent(fac, d, residual)
    chol = torch.linalg.cholesky(lam)
    np.savez(
        os.path.join(ctx.stage_dir(4), "latent.npz"),
        zhat=zhat.cpu().numpy(),
        lam=lam.cpu().numpy(),
        chol=chol.cpu().numpy(),
    )
    # eigenvalues, since the diagonal of Lambda hides directions fixed by the data
    std = torch.linalg.eigvalsh(lam).clamp(min=0).sqrt()
    print(
        f"INFO: stage 4, |zhat| = {zhat.norm():.3f}, posterior std of z between "
        f"{std.min():.2e} and {std.max():.2e}, {int((std < 0.1).sum())} of {len(std)} "
        f"directions below 0.1",
        flush=True,
    )
    for s in SPLITS:
        fac, s2 = t(prev["factor"][s]), torch.exp(t(prev["logs2"][s]))
        d = s2 - fac.pow(2).sum(-1)
        new_fac = fac @ chol
        io.save_split(
            ctx.run_dir,
            4,
            s,
            mu=(t(prev["mu"][s]) + fac @ zhat).cpu().numpy(),
            logs2=torch.log(d + new_fac.pow(2).sum(-1)).cpu().numpy(),
            factor=new_fac.float().cpu().numpy(),
        )


# ------------------------------------------------------------------ stage 5


def stage5(ctx: Context):
    h = ctx.cfg["heads"]
    prev = ctx.previous(4, ["mu", "factor"])
    data = ctx.tensors(DTYPES[h["dtype"]], mu=prev["mu"])
    net, logs2 = width_head(ctx, data, "refit", 5)
    torch.save(
        dict(state=net.state_dict(), config=h),
        os.path.join(ctx.stage_dir(5), "refit.pt"),
    )
    for s in SPLITS:
        s2 = torch.exp(logs2[s]).double().cpu().numpy()
        fac = prev["factor"][s].astype(np.float64)
        # keep the remaining correlated part below the refitted marginal variance
        frac = (fac**2).sum(-1) / s2
        scale = np.sqrt(
            np.minimum(1.0, h["max_corr_fraction"] / np.maximum(frac, 1e-300))
        )
        io.save_split(
            ctx.run_dir,
            5,
            s,
            mu=prev["mu"][s],
            logs2=np.log(s2),
            factor=(fac * scale[:, None]).astype(np.float32),
        )


# ------------------------------------------------------------------ stage 6


def stage6(ctx: Context):
    """
    Short-range kernel of the independent part, fitted on pairs of nearest training points.
    The predictive model of the base stage is copied, and kernel.npz holds the lengths.
    """
    k = ctx.cfg["kernel"]
    done = [s for s in range(1, 6) if io.stage_done(ctx.run_dir, s)]
    base = (
        int(k["base_stage"])
        if k["base_stage"] is not None
        else (done[-1] if done else None)
    )
    if base is None or base not in done:
        raise FileNotFoundError(
            f"stage 6 needs a finished stage 1-5 in {ctx.run_dir}, base stage {base}"
        )
    outs = {s: io.load_stage(ctx.run_dir, base, s) for s in SPLITS}
    if base == 1:
        if outs["train"]["mu"].shape[1] != 1:
            raise ValueError(
                "stage 6 on stage 1 needs a single surrogate network, use stage 2 for an ensemble"
            )
        if "rho" in outs["train"] and "loading" not in outs["train"]:
            raise ValueError(
                "stage 6 on a correlated stage 1 needs its training loadings, use stage 2 or "
                "predictor.save_loadings including train"
            )
    arrays = {}
    for s in SPLITS:
        fac = io.member_factor(outs[s])
        arrays[s] = dict(
            mu=outs[s]["mu"].astype(np.float64).reshape(-1),
            logs2=outs[s]["logs2"].astype(np.float64).reshape(-1),
            factor=(
                None if fac is None else fac.reshape(len(fac), -1).astype(np.float32)
            ),
        )
    prep = io.load_prep(ctx.run_dir)
    coords = {s: physical_coordinates(momenta_of_split(prep, s)) for s in SPLITS}
    mean, std = coords["train"].mean(0), coords["train"].std(0)
    u = {s: (coords[s] - mean) / std for s in SPLITS}
    rng = np.random.default_rng(int(ctx.cfg["seed"]))

    def terms(s, pairs):
        a = arrays[s]
        fac = None if a["factor"] is None else a["factor"].astype(np.float64)
        return pair_terms(
            *pairs, ctx.splits[s]["y"] - a["mu"], np.exp(a["logs2"]), fac, k["clip"]
        )

    pairs = neighbour_pairs(
        u["train"], int(k["neighbours"]), k["anchors"], rng, ctx.device
    )
    print(
        f"INFO: stage 6 on stage {base}, {len(pairs[0])} pairs of nearest training points",
        flush=True,
    )
    if k["metric"] not in ("diagonal", "full"):
        raise ValueError("kernel.metric must be diagonal or full")
    metric, nll_k, nll_0 = fit_metric(
        u["train"],
        pairs,
        terms("train", pairs),
        k["metric"] == "full",
        int(k["steps"]),
        float(k["lr"]),
        device=ctx.device,
    )
    kern = Kernel(metric, mean, std, base, int(k["features"]))
    kern.save(os.path.join(ctx.stage_dir(6), "kernel.npz"))

    # diagnostics only, nothing below is fitted
    vpairs = neighbour_pairs(
        u["valid"], int(k["neighbours"]), k["anchors"], rng, ctx.device
    )
    v_k, v_0 = pair_score(u["valid"] @ metric.T, vpairs, terms("valid", vpairs))
    a = arrays["test"]
    d = np.exp(a["logs2"]) - (
        0.0 if a["factor"] is None else (a["factor"].astype(np.float64) ** 2).sum(-1)
    )
    growth = variance_growth(
        u["test"] @ metric.T, np.sqrt(np.clip(d, 0.0, None)), 5000, rng
    )
    names = coordinate_names(N_PARTICLES)
    print(
        f"INFO: stage 6, pair NLL train {nll_k:+.5f} (without kernel {nll_0:+.5f}), "
        f"validation {v_k:+.5f} (without kernel {v_0:+.5f})",
        flush=True,
    )
    print(
        f"INFO: stage 6, {k['metric']} metric, lengths "
        + ", ".join(f"{n} {v:.3f}" for n, v in zip(names, kern.physical_lengths())),
        flush=True,
    )
    print(
        f"INFO: stage 6, the kernel raises the independent variance of the sum over all "
        f"{len(d)} test points by {100 * growth:.1f}%, for a denser sample in proportion to its size",
        flush=True,
    )
    with open(os.path.join(ctx.stage_dir(6), "kernel.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["coordinate", "length", "length_standardised"])
        writer.writerows(
            [n, float(x), float(z)]
            for n, x, z in zip(names, kern.physical_lengths(), kern.lengths)
        )
    for s in SPLITS:
        io.save_split(
            ctx.run_dir,
            6,
            s,
            **{key: v for key, v in arrays[s].items() if v is not None},
        )


STAGES = {1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5, 6: stage6}


def summary(run_dir: str, stage: int, splits: dict, y_std: float):
    """Accuracy and per-point calibration of a stage on the training and test splits."""
    for s in ("train", "test"):
        out = io.load_stage(run_dir, stage, s)
        mu, s2 = out["mu"].astype(np.float64), np.exp(out["logs2"].astype(np.float64))
        if mu.ndim == 2:
            # member mixture, sum of the mean width and the member spread
            s2, mu = s2.mean(1) + mu.var(1), mu.mean(1)
        y = splits[s]["y"]
        delta = np.abs(np.expm1(y_std * (mu - y)))
        pull = (y - mu) / np.sqrt(s2)
        q = np.percentile(pull, [15.87, 84.13])
        print(
            f"INFO: stage {stage} ({io.STAGE_NAMES[stage]}), {s}: median |Delta| {np.median(delta):.3e}, "
            f"99% {np.percentile(delta, 99):.3e}, pull width {0.5 * (q[1] - q[0]):.3f}",
            flush=True,
        )
