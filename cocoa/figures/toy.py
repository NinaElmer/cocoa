"""
1D illustration of the stages with exact labels. The paper shows the schematic of
paper/error_schematic.py instead.

    cocoa-figures configs/figures.yaml --only toy

Panels: surrogate, width, correlations, conditioning with width refit. The top row
shows the function, the bottom row the residual with respect to the truth. The
surrogate is a small ensemble with deliberately limited capacity, so its bias is
visible. Settings: width 6, 800 steps, amplitude 0.15, frequency 5.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from cocoa.figures.style import FONTSIZE, TEXTWIDTH  # noqa: E402

RANK = 4
WIN = (0.25, 0.85)
N_TRAIN = 400
N_ENS = 4


def mlp(n_out, width=32, depth=2):
    layers, n_in = [], 1
    for _ in range(depth):
        layers += [nn.Linear(n_in, width), nn.Tanh()]
        n_in = width
    layers.append(nn.Linear(n_in, n_out))
    return nn.Sequential(*layers)


def fit(net, loss_fn, steps, lr=3e-3):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
        sched.step()
    net.requires_grad_(False)


def make(out, width=6, steps=800, amp=0.15, freq=5.0):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        _make(out, width, steps, amp, freq)
    finally:
        torch.set_default_dtype(previous)


def _make(out, WIDTH, STEPS, AMP, FREQ):
    torch.manual_seed(3)
    rng = np.random.default_rng(3)

    def truth(x):
        return np.sin(2.5 * x) * np.exp(-0.3 * x) + AMP * np.sin(FREQ * x + 0.5)

    # exact training labels, sparser at large x
    x_train = np.sort(
        np.concatenate(
            [
                rng.uniform(0, 2.4, int(0.9 * N_TRAIN)),
                rng.uniform(2.4, 3.0, N_TRAIN - int(0.9 * N_TRAIN)),
            ]
        )
    )
    y_train = truth(x_train)
    x_grid = np.linspace(0, 3, 600)
    xt = torch.tensor(x_train)[:, None]
    yt = torch.tensor(y_train)
    xg = torch.tensor(x_grid)[:, None]

    # stage 1: surrogate, a small ensemble trained with MSE (deliberately limited capacity)
    members = []
    for k in range(N_ENS):
        torch.manual_seed(10 + k)
        net = mlp(1, width=WIDTH)
        fit(net, lambda: ((net(xt).squeeze(-1) - yt) ** 2).mean(), STEPS, lr=1e-2)
        members.append(net)
    with torch.no_grad():
        mu_train = torch.stack([m(xt).squeeze(-1) for m in members]).mean(0)
        mem_grid = torch.stack([m(xg).squeeze(-1) for m in members])
        mu_grid = mem_grid.mean(0)
    r_train = yt - mu_train
    r_grid = torch.tensor(truth(x_grid)) - mu_grid

    # stage 2: width network on the residuals of the trained surrogate
    sig_net = mlp(1)
    fit(
        sig_net,
        lambda: (
            0.5 * r_train**2 / sig_net(xt).squeeze(-1).exp()
            + 0.5 * sig_net(xt).squeeze(-1)
        ).mean(),
        3000,
    )

    def logs2(x):
        return sig_net(x).squeeze(-1)

    # stage 3: correlation network with the width fixed, batch likelihood with Sigma = D + F F^T
    corr_net = mlp(1 + RANK)
    with torch.no_grad():
        corr_net[-1].bias[0] = float(
            np.log(0.1 / 0.85)
        )  # rho = 0.1 at the start, as in cocoa

    def factor(x):
        out = corr_net(x)
        rho = 0.95 * torch.sigmoid(out[:, 0])
        u = out[:, 1:] / out[:, 1:].norm(dim=-1, keepdim=True)
        s = (0.5 * logs2(x)).exp()
        f = (s * rho)[:, None] * u
        d = s**2 * (1 - rho**2)
        return f, d

    def corr_loss():
        idx = torch.randperm(N_TRAIN)[:128]
        f, d = factor(xt[idx])
        dist = torch.distributions.LowRankMultivariateNormal(
            torch.zeros(len(idx)), f, d
        )
        return -dist.log_prob(r_train[idx]) / len(idx)

    fit(corr_net, corr_loss, 3000)

    # stage 4: condition the latent vector on all training residuals
    with torch.no_grad():
        f_tr, d_tr = factor(xt)
        g = f_tr / d_tr[:, None]
        lam = torch.linalg.inv(torch.eye(RANK) + f_tr.T @ g)
        zhat = lam @ (g.T @ r_train)
        f_g, d_g = factor(xg)
        corr_g = f_g @ zhat
        r_cond_train = r_train - f_tr @ zhat
        r_cond_grid = r_grid - corr_g

    # stage 5: refit the width on the corrected residuals
    ref_net = mlp(1)
    fit(
        ref_net,
        lambda: (
            0.5 * r_cond_train**2 / ref_net(xt).squeeze(-1).exp()
            + 0.5 * ref_net(xt).squeeze(-1)
        ).mean(),
        3000,
    )

    with torch.no_grad():
        s_g = (0.5 * logs2(xg)).exp().numpy()
        s_ref = (0.5 * ref_net(xg).squeeze(-1)).exp().numpy()
        f_g, d_g = f_g.numpy(), d_g.numpy()

    # ------------------------------------------------------------------ plot
    c_pred, c_sig, c_corr, c_cond = "#2a9d55", "#e07b00", "#1f5fbf", "#8a3ab9"
    fig, axs = plt.subplots(
        2,
        4,
        figsize=(TEXTWIDTH, 0.46 * TEXTWIDTH),
        sharex=True,
        sharey="row",
        gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0),
    )
    xs = x_grid
    f_true = truth(xs)
    r = r_grid.numpy()
    mu = mu_grid.numpy()
    mu_cond = mu + corr_g.numpy()
    draws = [f_g @ rng.standard_normal(RANK) for _ in range(4)]

    # top row: the same function in every panel
    panels = [
        (mu, None, None, c_pred, r"$A_\mathrm{NN}$"),
        (mu, s_g, c_sig, c_pred, r"$A_\mathrm{NN}$"),
        (mu, s_g, c_sig, c_pred, r"$A_\mathrm{NN}$"),
        (mu_cond, s_ref, c_cond, c_cond, r"$A'_\mathrm{NN} \pm \sigma'$"),
    ]
    titles = [
        "Stage 1: surrogate",
        "Stage 2: width",
        "Stage 3: correlations",
        "Stages 4, 5: conditioning",
    ]
    for j, (m, s, cband, cline, lab) in enumerate(panels):
        ax = axs[0, j]
        ax.plot(xs, f_true, color="black", lw=1.2, label=r"$A_\mathrm{true}$")
        if j == 0:
            ax.scatter(
                x_train[::3],
                y_train[::3],
                s=2,
                color="grey",
                zorder=3,
                label="training points",
            )
            for k, mm in enumerate(mem_grid.numpy()):
                ax.plot(
                    xs,
                    mm,
                    color=c_pred,
                    lw=0.6,
                    alpha=0.5,
                    label="members" if k == 0 else None,
                )
        if s is not None and j != 2:
            ax.fill_between(xs, m - s, m + s, color=cband, alpha=0.35, lw=0)
        if j == 2:
            for k, d in enumerate(draws):
                ax.plot(
                    xs,
                    mu + d,
                    color=c_corr,
                    lw=0.8,
                    alpha=0.8,
                    label=r"$A_\mathrm{NN} + \sum_a F_a z_a$" if k == 0 else None,
                )
        ax.plot(xs, m, color=cline, lw=1.4, label=lab)
        ax.set_title(titles[j], fontsize=FONTSIZE - 1)

    # bottom row: residual with respect to the truth, same axes in every panel
    scale = 1.25 * np.abs(r).max()
    for j in range(4):
        ax = axs[1, j]
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_ylim(-scale, scale)
        ax.set_xlabel("$x$")
        if j < 3:
            ax.plot(xs, -r, color="black", lw=1.2)
        if j == 0:
            for mm in mem_grid.numpy():
                ax.plot(xs, mm - f_true, color=c_pred, lw=0.6, alpha=0.5)
        if j == 1:
            ax.fill_between(xs, -s_g, s_g, color=c_sig, alpha=0.35, lw=0)
        if j == 2:
            ax.fill_between(xs, -s_g, s_g, color=c_sig, alpha=0.15, lw=0)
            for d in draws:
                ax.plot(xs, d, color=c_corr, lw=0.8, alpha=0.8)
        if j == 3:
            ax.plot(xs, -r, color="black", lw=0.8, ls="--", alpha=0.35)
            ax.plot(xs, mu_cond - f_true, color="black", lw=1.2)
            ax.fill_between(xs, -s_ref, s_ref, color=c_cond, alpha=0.35, lw=0)
    axs[1, 0].set_ylabel(r"$A_\mathrm{NN} - A_\mathrm{true}$")
    axs[0, 0].set_ylabel("$A$")
    handles, labels = {}, []
    for ax in axs[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in handles:
                handles[lab] = h
                labels.append(lab)
    fig.legend(
        [handles[lab] for lab in labels],
        labels,
        loc="lower center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, -0.01),
        handlelength=1.2,
        handletextpad=0.5,
        columnspacing=1.0,
        markerscale=2,
    )
    for ax in axs.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.4, h_pad=0)
    fig.subplots_adjust(hspace=0)
    fig.savefig(out)
    plt.close(fig)
    print(
        f"rms residual train {r_train.pow(2).mean().sqrt():.4f} -> {r_cond_train.pow(2).mean().sqrt():.4f}, "
        f"grid {r_grid.pow(2).mean().sqrt():.4f} -> {r_cond_grid.pow(2).mean().sqrt():.4f}"
    )
