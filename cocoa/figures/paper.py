"""
Figures and the results table of the paper from cocoa-run directories.

    cocoa-figures configs/figures.yaml                      all figures listed in the file
    cocoa-figures configs/figures.yaml --only accuracy,pulls

Every run is shown with the uncertainties as trained (stage 1) and staged (its last
finished stage of 1-5, or the kernel stage 6 where the kernel sits on that stage). For a
run with the kernel, the observable coverage adds a column with it, and the distributions,
the pooled coverage and the table include it.
Coverage in observable space is read from the
coverage_stage<N>.json of a run if cocoa-coverage was run before, and computed and
stored there otherwise.
The entries rank_scan, distributions, pooled and neighbours take a run, a list of runs or
glob patterns, for example results/*_paper_r128_s? for all seeds of one rank. A grid entry
takes a run or a pattern that matches exactly one run.

Figures (names for --only):
    toy            1D illustration of the stages
    rank_scan      accuracy against the rank of the training loss
    pulls          pulls in log-amplitude space (pulls_l.pdf) and amplitude space (pulls_a.pdf)
    calibration    per-point calibration curves
    accuracy       relative deviation |Delta| of stage-1 and conditioned surrogates
    distributions  kinematic distributions with pulls per bin, pooled over trainings
    observables    coverage of bins and sums, relative and flat weights
    pooled         observable coverage pooled over independent trainings
    neighbours     coverage of sums over nearest neighbours with and without the kernel,
                   pooled over independent trainings with the kernel of stage 6
    table          table.json with accuracy, pull widths, coverage and NLL of every run
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.legend_handler import HandlerBase  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from cocoa import coverage as cov  # noqa: E402
from cocoa import io  # noqa: E402
from cocoa.kernel import Kernel  # noqa: E402
from cocoa.figures.style import FONTSIZE, TEXTWIDTH, pct, setup  # noqa: E402

COLORS = ["C0", "C3", "C2", "C1", "C4", "C7"]
# with the kernel, in the order of the entries: the heteroscedastic and the conditioned
# rank-128 surrogate take their colours of the observables figure of the paper
NEIGHBOUR_COLORS = ["#D55E00", "#009E73", "#0072B2", "#CC79A7"]
NO_KERNEL_COLOR = "0.55"
LEVEL_STYLES = (("0.683", "-", "o"), ("0.954", "--", "D"))
STAGE_TITLES = ("as trained", "staged")
# process at the top right of the panels, as in the other figures of the paper
PROCESS = r"$\mathrm{g}\mathrm{g} \to \gamma\gamma\mathrm{g}$"
FIGURES = (
    "toy",
    "rank_scan",
    "pulls",
    "calibration",
    "accuracy",
    "distributions",
    "observables",
    "pooled",
    "neighbours",
    "table",
)
DEFAULTS = {
    "out_dir": "figures",
    "usetex": "auto",
    "n_rep": 1000,
    "seed": 0,
    "grid": None,
    "rank_scan": None,
    "distributions": None,
    "distribution_bins": 50,
    "distribution_observables": ["m_aa", "dR_aj"],
    "distribution_stage": None,
    "pooled": None,
    "neighbours": None,
    "toy": True,
}


# ------------------------------------------------------------------ evaluation


_CACHE = {}


def kernel_base(run_dir: str):
    """Stage the kernel of stage 6 sits on, None without stage 6."""
    return Kernel.load(run_dir).base_stage if io.stage_done(run_dir, 6) else None


def final_stage(run_dir: str) -> int:
    """
    Last finished stage of 1-5, or 6 if its kernel sits on that stage. A kernel on an earlier
    stage, such as the width fit of stage 2 of a heteroscedastic run, is left out: it would
    replace the later stages.
    """
    done = [s for s in range(1, 6) if io.stage_done(run_dir, s)]
    if not done:
        raise FileNotFoundError(f"no finished stage in {run_dir}")
    return 6 if kernel_base(run_dir) == done[-1] else done[-1]


def reduce(run_dir: str, stage: int) -> dict:
    """
    Per-point accuracy, pulls, PIT values and NLL of one stage on the test split. Delta compares
    the median A_0 = exp(y_std mu + y_mean) with the truth, like the relative weights of the
    coverage, while the paper writes the mean A_NN = A_0 exp(w^2 / 2). The two differ by a relative
    w^2 / 2, far below |Delta| for the widths w of the paper. The amplitude pull t_a uses the mean.
    """
    key = (os.path.abspath(run_dir), stage)
    if key in _CACHE:
        return _CACHE[key]
    run = io.load_run(run_dir, stage, momenta=False)
    mu, s2, y = run["mu"], run["sigma2"], run["y_true"]
    std, off = run["std"], run["mean"]
    mean = mu.mean(axis=1)
    var = s2.mean(axis=1) + mu.var(axis=1)  # member mixture
    a_true = np.exp(std * y + off)
    a_nn = np.exp(std * mean + off)
    w2 = std**2 * var
    a_mean = a_nn * np.exp(0.5 * w2)  # mean of the log-normal
    out = dict(
        delta=(a_nn - a_true) / a_true,
        t_l=(y - mean) / np.sqrt(var),
        t_a=(a_true - a_mean) / (a_mean * np.sqrt(np.expm1(w2))),
        pit=cov.pit_values(mu, s2, y),
        nll=cov.mixture_nll(mu, s2, y),
    )
    _CACHE[key] = out
    return out


def coverage_result(
    run_dir: str, stage: int, n_rep: int, seed: int, neighbours=False
) -> dict:
    """
    Read cached coverage or compute it with the shared CPU streaming implementation.
    neighbours: the cached file must contain the sums over nearest neighbours.
    """
    path = os.path.join(run_dir, f"coverage_stage{stage}.json")
    if os.path.exists(path):
        with open(path) as f:
            cached = json.load(f)
        has_kernel = stage != 6 or all(
            "kernel" in cached.get("observables", {}).get(w, {})
            for w in ("relative", "flat")
        )
        has_neighbours = not neighbours or "neighbour_counts" in cached
        if has_kernel and has_neighbours and "subset_counts" in cached:
            return cached
        why = (
            "overlapping subsets"
            if "subset_counts" not in cached
            else "no cached kernel results" if not has_kernel else "no neighbour sums"
        )
        print(f"INFO: rebuilding coverage with {why}: {path}", flush=True)
    print(f"INFO: computing coverage of {run_dir}, stage {stage} (CPU)", flush=True)
    res, _ = cov.evaluate(
        cov.load_run(run_dir, stage), n_rep, np.random.default_rng(seed)
    )
    res["run_dir"] = os.path.abspath(run_dir)
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    return res


def observable_variant(per: dict, include_kernel=True) -> str:
    """Most complete available observable covariance model."""
    for variant in (
        ("kernel", "full", "diagonal") if include_kernel else ("full", "diagonal")
    ):
        if variant in per:
            return variant
    raise ValueError("coverage has no supported observable variant")


def width68(t: np.ndarray) -> float:
    lo, hi = np.percentile(t[np.isfinite(t)], [15.87, 84.13])
    return 0.5 * (hi - lo)


def label_colors(grid: dict) -> dict:
    """One colour per label, the same in every group."""
    labels = list(
        dict.fromkeys(label for entries in grid.values() for label in entries)
    )
    return {label: COLORS[k % len(COLORS)] for k, label in enumerate(labels)}


def runs_of(grid: dict):
    colors = label_colors(grid)
    for group, entries in grid.items():
        for label, run_dir in entries.items():
            yield group, label, colors[label], run_dir


# ------------------------------------------------------------------ helpers


class HandlerStacked(HandlerBase):
    """Legend handle with a tuple of lines drawn above each other."""

    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        n = len(orig_handle)
        out = []
        for k, h in enumerate(orig_handle):
            y = -ydescent + height * (0.5 + 0.22 * (n - 1 - 2 * k) / max(n - 1, 1))
            out.append(
                plt.Line2D(
                    [-xdescent, -xdescent + width],
                    [y, y],
                    color=h.get_color(),
                    lw=h.get_linewidth(),
                    ls=h.get_linestyle(),
                    transform=trans,
                )
            )
        return out


def grid_figure(
    cfg,
    fname,
    plot_fn,
    xlabel,
    ylabel,
    ref_fn=None,
    legend="below",
    extra=(),
    kernel_column=False,
    pdf=None,
):
    """One row per group, as-trained/staged columns and an optional kernel comparison."""
    grid = cfg["grid"]
    groups = list(grid)
    titles = (*STAGE_TITLES, "staged + kernel") if kernel_column else STAGE_TITLES
    # the text width for any number of columns
    fig, axs = plt.subplots(
        len(groups),
        len(titles),
        figsize=(TEXTWIDTH, 0.34 * TEXTWIDTH * len(groups)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    handles, colors = {}, label_colors(grid)
    for i, group in enumerate(groups):
        for label, run_dir in grid[group].items():
            color = colors[label]
            for j, stage in enumerate((1, final_stage(run_dir))):
                plot_fn(axs[i, j], run_dir, stage, color)
            if kernel_column and final_stage(run_dir) == 6:
                plot_fn(axs[i, 2], run_dir, 6, color, variant="kernel")
            handles[label] = plt.Line2D([], [], color=color, lw=1.1, label=label)
        for j in range(len(titles)):
            if ref_fn is not None:
                ref_fn(axs[i, j])
            if i == 0:
                axs[i, j].set_title(titles[j])
            if i == len(groups) - 1:
                axs[i, j].set_xlabel(xlabel)
        axs[i, 0].set_ylabel(f"{group}\n{ylabel}")
    hl = list(handles.values()) + list(extra)
    if legend == "below":
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.legend(
            handles=hl, loc="lower center", ncol=len(hl), bbox_to_anchor=(0.5, 0)
        )
    else:
        axs[0, 0].legend(handles=hl, handlelength=1.2, handletextpad=0.5, **legend)
        fig.tight_layout()
    fig.savefig(os.path.join(cfg["out_dir"], fname))
    if pdf is not None:
        pdf.savefig(fig)
    plt.close(fig)


# ------------------------------------------------------------------ figures


def fig_pulls(cfg):
    bins = np.linspace(-5, 5, 51)
    xg = np.linspace(-5, 5, 400)

    def gauss(ax):
        ax.plot(
            xg,
            np.exp(-0.5 * xg**2) / np.sqrt(2 * np.pi),
            color="black",
            lw=0.7,
            ls="--",
        )
        ax.set(yscale="log", ylim=(1e-4, 3))

    for key, fname, label in (
        ("t_l", "pulls_l.pdf", r"$t_\ell$"),
        ("t_a", "pulls_a.pdf", r"$t_A$"),
    ):

        def plot(ax, run_dir, stage, color, key=key):
            t = reduce(run_dir, stage)[key]
            t = t[np.isfinite(t)]
            ax.hist(
                np.clip(t, -5, 5),
                bins=bins,
                density=True,
                histtype="step",
                color=color,
                lw=1.0,
            )

        grid_figure(cfg, fname, plot, label, "normalised", ref_fn=gauss)


def fig_calibration(cfg):
    nominal = np.linspace(0, 1, 51)

    def plot(ax, run_dir, stage, color):
        pit = reduce(run_dir, stage)["pit"]
        ax.plot(
            nominal,
            [np.mean(np.abs(pit - 0.5) <= lvl / 2) for lvl in nominal],
            color=color,
            lw=1.1,
        )

    def diag(ax):
        ax.plot([0, 1], [0, 1], color="black", lw=0.7, ls="--")
        ax.set(xlim=(0, 1), ylim=(0, 1))

    grid_figure(
        cfg,
        "calibration.pdf",
        plot,
        "nominal coverage",
        "observed coverage",
        ref_fn=diag,
    )


def fig_accuracy(cfg):
    grid = cfg["grid"]
    bins = np.logspace(-9, -1, 55)
    fig, axs = plt.subplots(
        1, 2 * len(grid), figsize=(2 * TEXTWIDTH, 0.42 * TEXTWIDTH), squeeze=False
    )
    colors = label_colors(grid)
    for i, (group, entries) in enumerate(grid.items()):
        handles = []
        for label, run_dir in entries.items():
            color = colors[label]
            for stage, ls in ((1, "--"), (final_stage(run_dir), "-")):
                d = np.abs(reduce(run_dir, stage)["delta"])
                # Fold underflow and overflow into the first and last bins.
                for ax in axs[0, 2 * i : 2 * i + 2]:
                    ax.hist(
                        np.clip(d, bins[0], bins[-1]),
                        bins=bins,
                        weights=np.ones_like(d) / len(d),
                        histtype="step",
                        color=color,
                        lw=1.0,
                        ls=ls,
                    )
            handles.append(
                (
                    plt.Line2D([], [], color=color, lw=1.0, ls="--"),
                    plt.Line2D([], [], color=color, lw=1.0),
                )
            )
        for ax, yscale in zip(axs[0, 2 * i : 2 * i + 2], ("linear", "log")):
            ax.set(
                xscale="log",
                yscale=yscale,
                xlim=(bins[0], bins[-1]),
                xlabel=r"$|\Delta|$",
            )
            #    title=f"{group} ({yscale} y)")
            ax.xaxis.set_major_locator(
                matplotlib.ticker.LogLocator(base=10, numticks=12)
            )
            ax.xaxis.set_minor_locator(
                matplotlib.ticker.LogLocator(
                    base=10, subs=np.arange(2, 10), numticks=100
                )
            )
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if yscale == "linear":
                ax.set_ylim(bottom=0)
            ax.legend(
                handles,
                list(entries),
                loc="upper left",
                handler_map={tuple: HandlerStacked()},
                handlelength=1.6,
                handleheight=1.0,
                handletextpad=0.5,
            )
    axs[0, 0].set_ylabel("fraction of test points")
    fig.tight_layout()
    fig.savefig(os.path.join(cfg["out_dir"], "accuracy.pdf"))
    plt.close(fig)


def fig_observables(cfg, usetex):
    p = pct(usetex)
    has_kernel = any(
        final_stage(run_dir) == 6 for _, _, _, run_dir in runs_of(cfg["grid"])
    )
    # the three columns with the kernel are narrower: fewer ticks, the bins further left
    x_bins = 0.15 if has_kernel else 0.35
    ticks = (
        ([x_bins, 1, 100, 10000], ["bins", "1", r"$10^2$", r"$10^4$"])
        if has_kernel
        else (
            [x_bins, 1, 10, 100, 1000, 10000],
            ["bins", "1", "10", r"$10^2$", r"$10^3$", r"$10^4$"],
        )
    )

    # runs of one row side by side, so that their error bars do not overlap
    shift = {}
    for entries in cfg["grid"].values():
        for k, run_dir in enumerate(entries.values()):
            shift[run_dir] = 1.12 ** (k - (len(entries) - 1) / 2)

    def page(weights, pdf):
        def plot(ax, run_dir, stage, color, variant=None):
            res = coverage_result(run_dir, stage, cfg["n_rep"], cfg["seed"])
            per = res["observables"][weights]
            e = per[variant or observable_variant(per, include_kernel=False)]
            sizes = sorted(e["subsets"], key=int)
            n = np.array([int(s) for s in sizes]) * shift[run_dir]
            m = np.array([res["subset_counts"][s] for s in sizes])
            for lvl, ls, marker in (("0.683", "-", "s"), ("0.954", "--", "D")):
                # scatter of a calibrated model's coverage of m disjoint sums
                p_sub = np.array([e["subsets"][s][lvl] for s in sizes])
                ax.errorbar(
                    n,
                    p_sub,
                    yerr=cov.binomial_error(float(lvl), m),
                    ls=ls,
                    marker="o",
                    ms=3,
                    color=color,
                    lw=1.0,
                    elinewidth=0.8,
                    capsize=1.5,
                )
                p_bin = e["histogram_bins"][lvl]
                ax.errorbar(
                    [x_bins * shift[run_dir]],
                    [p_bin],
                    yerr=[cov.binomial_error(float(lvl), cov.hist_count(res))],
                    marker=marker,
                    ms=4.5,
                    color=color,
                    mfc=color if lvl == "0.683" else "none",
                    elinewidth=0.8,
                    capsize=1.5,
                )

        def levels(ax):
            for lvl in (0.683, 0.954):
                ax.axhline(lvl, color="black", lw=0.7, ls=":")
            ax.set(xscale="log", ylim=(0, 1.03))
            ax.set_xticks(*ticks)

        styles = [
            plt.Line2D([], [], color="black", lw=1.0, ls=ls, label=lab)
            for ls, lab in (("-", f"68{p}"), ("--", f"95{p}"))
        ]
        grid_figure(
            cfg,
            f"observables_{weights}.pdf",
            plot,
            r"points per sum $n$",
            "coverage",
            ref_fn=levels,
            extra=styles,
            kernel_column=has_kernel,
            pdf=pdf,
        )

    with PdfPages(os.path.join(cfg["out_dir"], "observables.pdf")) as pdf:
        for weights in ("relative", "flat"):
            page(weights, pdf)


def fig_rank_scan(cfg):
    scan = {
        int(r): ([v] if isinstance(v, str) else list(v))
        for r, v in cfg["rank_scan"].items()
    }
    ranks = sorted(scan)
    xp = np.array([0.5 if r == 0 else r for r in ranks], float)
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 0.42 * TEXTWIDTH))
    for ax, (k, title) in zip(
        axs,
        (
            (0, r"median $|\Delta|$"),
            (1, r"99" + pct(plt.rcParams["text.usetex"]) + r" quantile of $|\Delta|$"),
        ),
    ):
        # the two curves side by side at each rank, so their error bars do not overlap
        for (stage_of, color, ls, label), shift in zip(
            (
                (lambda d: 1, "C0", "--", "surrogate after step 1"),
                (final_stage, "C3", "-", "conditioned"),
            ),
            (0.93, 1.07),
        ):
            vals = []
            for r in ranks:
                q = [
                    np.percentile(np.abs(reduce(d, stage_of(d))["delta"]), [50, 99])[k]
                    for d in scan[r]
                ]
                vals.append((np.mean(q), np.min(q), np.max(q)))
            vals = np.array(vals)
            # mean over the seeds, the error bar from the smallest to the largest seed
            yerr = np.array([vals[:, 0] - vals[:, 1], vals[:, 2] - vals[:, 0]])
            ax.errorbar(
                xp * shift,
                vals[:, 0],
                yerr=yerr if any(len(scan[r]) > 1 for r in ranks) else None,
                marker="o",
                ms=3,
                ls=ls,
                color=color,
                lw=1.0,
                elinewidth=0.8,
                capsize=2,
                label=label,
            )
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="rank $R$ of the training loss",
            title=title,
        )
        ax.set_xticks(xp, [("het" if r == 0 else str(r)) for r in ranks])
        # one point smaller and narrow margins, so that 128 and 256 do not run into each other
        ax.tick_params(axis="x", labelsize=FONTSIZE - 1)
        ax.set_xlim(xp[0] / 1.3, xp[-1] * 1.3)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    handles, labels = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(
        handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 0)
    )
    fig.savefig(os.path.join(cfg["out_dir"], "rank_scan.pdf"))
    plt.close(fig)
    rank_scan_numbers(scan)


def rank_scan_numbers(scan: dict):
    """Means over the trainings of each rank of the numbers the paper quotes for the rank scan."""
    print(
        "INFO: rank scan, means over the trainings: median and 99% quantile of |Delta| as trained (stage 1) "
        "and staged, and the per-point coverage at the 68.3% and 95.4% levels staged"
    )
    for r in sorted(scan):
        rows = []
        for d in scan[r]:
            first, last = reduce(d, 1), reduce(d, final_stage(d))
            a, b = np.abs(first["delta"]), np.abs(last["delta"])
            rows.append(
                [
                    np.median(a),
                    np.percentile(a, 99),
                    np.median(b),
                    np.percentile(b, 99),
                    *(
                        np.mean(np.abs(last["pit"] - 0.5) <= level / 2)
                        for level in cov.LEVELS
                    ),
                ]
            )
        m = np.mean(rows, axis=0)
        print(
            f"INFO:   R = {r:3d}, {len(rows)} trainings: median {m[0]:.2e} -> {m[2]:.2e} (factor {m[0] / m[2]:.1f}), "
            f"99% quantile {m[1]:.2e} -> {m[3]:.2e}, coverage {m[4]:.3f} and {m[5]:.3f}",
            flush=True,
        )


HIST_GAP = (
    0.06  # gap between the last pull panel and the pull histogram, in panel widths
)
OBSERVABLES = {  # name: label, observable of the momenta (g, g, photon, photon, g), logarithmic y axis
    "m_aa": (
        r"$m_{\gamma\gamma}$ [GeV]",
        lambda p: cov.inv_mass(p[:, 2] + p[:, 3]),
        True,
    ),
    "y_aa": (r"$y_{\gamma\gamma}$", lambda p: cov.rapidity(p[:, 2] + p[:, 3]), False),
    "pt_a1": (r"$p_{T,\gamma_1}$ [GeV]", lambda p: cov.pt(p[:, 2:4]).max(axis=1), True),
    "dR_aj": (
        r"$\Delta R_{\gamma j}^{\mathrm{min}}$",
        lambda p: np.minimum(
            cov.delta_r(p[:, 2], p[:, 4]), cov.delta_r(p[:, 3], p[:, 4])
        ),
        False,
    ),
}


def distribution_stage(run_dir: str, wanted) -> int:
    """Stage of the distributions: wanted if finished, else the stage of the staged curves."""
    if wanted is not None and io.stage_done(run_dir, int(wanted)):
        return int(wanted)
    return final_stage(run_dir)


def distribution_bins(
    run_dir: str, stage: int, shown: list, edges: list, n_rep: int, rng
) -> dict:
    """Truth, replica median and pull of every bin of the shown observables on the test split."""
    run = io.load_run(run_dir, stage)
    n = run["mu"].shape[0]
    a_true = np.exp(run["std"] * run["y_true"] + run["mean"])
    a_ref = np.exp(run["std"] * run["mu"].mean(axis=1) + run["mean"])
    sets = []
    for (_, observable, _), e in zip(shown, edges):
        idx = np.searchsorted(e, observable(run["momenta"]), side="right") - 1
        sets += [np.flatnonzero(idx == b) for b in range(len(e) - 1)]
    m = cov.membership(sets, n, 1.0 / a_ref)
    # with the kernel of stage 6 the replicas include the correlated local error
    variant = (
        "kernel"
        if run.get("kernel") is not None
        else "full" if run["factor"] is not None else "diagonal"
    )
    reps = cov.replica_sums(run, [m], variant, n_rep, rng)[0]
    print(f"INFO: distributions, stage {stage} ({variant}) of {run_dir}", flush=True)
    # pull centred on the replica median and scaled by half the central 68.3% replica interval
    half = cov.LEVELS[0] / 2
    q = np.quantile(reps, [0.5 - half, 0.5, 0.5 + half], axis=0)
    truth = m @ a_true
    with np.errstate(invalid="ignore", divide="ignore"):  # empty bins
        pull = (truth - q[1]) / (0.5 * (q[2] - q[0]))
    return dict(n=n, truth=truth, median=q[1], pull=pull)


def fig_distributions(cfg, usetex):
    """
    Distributions of the first run and the pulls per bin of all runs (independent trainings),
    with their histogram against a standard normal density. Every run is evaluated at the stage of
    the staged curves, with the kernel where it has one, or at distribution_stage if set and finished.
    The legend uses the words of the caption in the paper.
    """
    runs = cfg["distributions"]
    runs = [runs] if isinstance(runs, str) else list(runs)
    unknown = set(cfg["distribution_observables"]) - set(OBSERVABLES)
    if unknown:
        raise KeyError(
            f"unknown distribution_observables {sorted(unknown)}, choose from {list(OBSERVABLES)}"
        )
    shown = [OBSERVABLES[name] for name in cfg["distribution_observables"]]
    rng = np.random.default_rng(cfg["seed"])
    momenta = io.momenta_of_split(io.load_prep(runs[0]), "test")
    edges = [
        np.linspace(
            *np.quantile(observable(momenta), [0.005, 0.995]),
            cfg["distribution_bins"] + 1,
        )
        for _, observable, _ in shown
    ]
    res = [
        distribution_bins(
            d,
            distribution_stage(d, cfg["distribution_stage"]),
            shown,
            edges,
            cfg["n_rep"],
            rng,
        )
        for d in runs
    ]
    first = res[0]
    pulls = np.concatenate([r["pull"] for r in res])
    pulls = pulls[np.isfinite(pulls)]
    n_obs = len(shown)
    fig = plt.figure(figsize=(TEXTWIDTH, 0.56 * TEXTWIDTH))
    # the pull histogram sits right next to the last pull panel and keeps its width for any number of observables
    outer = fig.add_gridspec(
        1, 2, width_ratios=[n_obs, 0.15 * n_obs], wspace=HIST_GAP / (0.575 * n_obs)
    )
    gs = outer[0].subgridspec(2, n_obs, height_ratios=[1.6, 1], hspace=0.07, wspace=0.3)
    side = outer[1].subgridspec(2, 1, height_ratios=[1.6, 1], hspace=0.07)
    start = 0
    for j, ((name, _, log), e) in enumerate(zip(shown, edges)):
        s = slice(start, start + len(e) - 1)
        start = s.stop
        norm = 1.0 / (first["n"] * np.diff(e))
        top = fig.add_subplot(gs[0, j])
        top.set_title(PROCESS, loc="right", fontsize=FONTSIZE - 1)
        top.stairs(first["median"][s] * norm, e, color="C3", lw=1.2)
        top.stairs(first["truth"][s] * norm, e, color="black", lw=1.0, ls=(0, (3, 2)))
        if log:
            top.set_yscale("log")
        else:
            top.set_ylim(bottom=0)
        top.tick_params(labelbottom=False)
        ax = fig.add_subplot(gs[1, j], sharex=top)
        ax.axhspan(-2, 2, color="0.9", lw=0)
        ax.axhspan(-1, 1, color="0.78", lw=0)
        ax.axhline(0, color="black", lw=0.5)
        # one point per bin and training, the trainings side by side within the bin
        for k, r in enumerate(res):
            shift = (k - 0.5 * (len(res) - 1)) / len(res) * 0.7 * np.diff(e)
            ax.plot(
                0.5 * (e[:-1] + e[1:]) + shift,
                np.clip(r["pull"][s], -3.9, 3.9),
                "o",
                ms=2.2 if len(res) == 1 else 1.4,
                color="C3",
                mew=0,
            )
        ax.set(ylim=(-4, 4), yticks=[-2, 0, 2], xlabel=name)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        if j == 0:
            # with the relative weights the histograms show the distribution of the test points
            top.set_ylabel("normalised")
            ax.set_ylabel("pull")
        else:
            ax.tick_params(labelleft=False)
    ax = fig.add_subplot(side[1], sharey=ax)
    ax.hist(
        np.clip(pulls, -3.99, 3.99),
        bins=np.linspace(-4, 4, 21),
        density=True,
        orientation="horizontal",
        color="C3",
        alpha=0.5,
        lw=0,
    )
    t = np.linspace(-4, 4, 200)
    ax.plot(np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi), t, color="black", lw=0.9, ls=":")
    ax.axhline(0, color="black", lw=0.5)
    ax.set(ylim=(-4, 4), yticks=[-2, 0, 2], xticks=[], xlabel="all bins")
    ax.tick_params(labelleft=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    inside = [100 * np.mean(np.abs(pulls) <= k) for k in (1, 2)]
    print(
        f"INFO: distributions, {len(pulls)} bins of {len(runs)} trainings, "
        f"|pull| < 1 in {inside[0]:.0f}%, < 2 in {inside[1]:.0f}%"
    )
    handles = [
        plt.Line2D([], [], color="black", lw=1.0, ls=(0, (3, 2))),
        plt.Line2D([], [], color="C3", lw=1.2),
        plt.Line2D([], [], color="C3", marker="o", ls="none", ms=3),
        plt.Rectangle((0, 0), 1, 1, color="0.78", lw=0),
        plt.Rectangle((0, 0), 1, 1, color="0.9", lw=0),
        plt.Line2D([], [], color="black", lw=0.9, ls=":"),
    ]
    labels = [
        "true",
        "replica median",
        "pull per bin",
        r"$|t| \leq 1$",
        r"$|t| \leq 2$",
        "standard normal",
    ]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.03),
        columnspacing=1.5,
        handlelength=1.6,
    )
    fig.subplots_adjust(left=0.1, right=0.99, top=0.98, bottom=0.25)
    fig.savefig(os.path.join(cfg["out_dir"], "distributions.pdf"))
    plt.close(fig)


def pooled_result(runs, stage_of, n_rep, seed, neighbours=False):
    items = [
        coverage_result(d, stage_of(d), n_rep, seed, neighbours=neighbours)
        for d in runs
    ]
    # Mixed-stage groups can only pool variants evaluated for every training.
    common = {
        w: set.intersection(*(set(item["observables"][w]) for item in items))
        for w in ("relative", "flat")
    }
    if any(
        "kernel" in item["observables"][w] and "kernel" not in common[w]
        for item in items
        for w in common
    ):
        print(
            "WARNING: pooled group mixes runs with and without kernel coverage; "
            "kernel comparison omitted for this group",
            flush=True,
        )
    items = [
        dict(
            item,
            observables={
                w: {v: item["observables"][w][v] for v in sorted(variants)}
                for w, variants in common.items()
            },
        )
        for item in items
    ]
    pooled = cov.average_results(items)
    pooled["universe_spread"] = cov.universe_spread(items)
    return pooled


def fig_pooled(cfg, usetex):
    entries = cfg["pooled"]
    curves = []
    for k, (label, runs) in enumerate(entries.items()):
        color = COLORS[k % len(COLORS)]
        curves.append(
            (
                f"{label}, as trained",
                color,
                "--",
                pooled_result(runs, lambda d: 1, cfg["n_rep"], cfg["seed"]),
                False,
            )
        )
        staged = pooled_result(runs, final_stage, cfg["n_rep"], cfg["seed"])
        curves.append((f"{label}, staged", color, "-", staged, False))
        if all("kernel" in staged["observables"][w] for w in ("relative", "flat")):
            curves.append((f"{label}, staged + kernel", color, "-.", staged, True))
    n_runs = len(next(iter(entries.values())))
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 0.48 * TEXTWIDTH), sharey=True)
    for ax, weights in zip(axs, ("flat", "relative")):
        for k, (label, color, style, d, include_kernel) in enumerate(curves):
            per = d["observables"][weights]
            variant = observable_variant(per, include_kernel=include_kernel)
            e = per[variant]
            sizes = sorted(e["subsets"], key=int)
            n = np.array([int(s) for s in sizes])
            shift = 1 + 0.06 * (k - len(curves) / 2)
            # binomial scatter of one calibrated training: the trainings share the test set,
            # so pooling them does not add independent sums
            p_sub = np.array([e["subsets"][s]["0.683"] for s in sizes])
            m = np.array([d["subset_counts"][s] for s in sizes])
            ax.errorbar(
                n * shift,
                p_sub,
                yerr=cov.binomial_error(0.683, m),
                ls=style,
                color=color,
                marker="o",
                ms=3,
                lw=1.0,
                capsize=2,
                label=label,
            )
            p_bin = e["histogram_bins"]["0.683"]
            ax.errorbar(
                [0.35 * shift],
                [p_bin],
                yerr=[cov.binomial_error(0.683, cov.hist_count(d))],
                color=color,
                marker="s",
                ms=3.5,
                capsize=2,
                mfc="none" if style == "--" else color,
            )
        ax.axhline(0.683, color="black", lw=0.8, ls=":")
        ax.set(
            xscale="log",
            ylim=(0, 1.03),
            title=f"{weights} weights",
            xlabel=r"points per sum $n$",
        )
        ax.set_xticks(
            [0.35, 1, 10, 100, 1000, 10000],
            ["bins", "1", "10", r"$10^2$", r"$10^3$", r"$10^4$"],
        )
    axs[0].set_ylabel(f"68{pct(usetex)} coverage, {n_runs} trainings")
    axs[0].legend(loc="lower left", handlelength=1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg["out_dir"], "pooled.pdf"))
    plt.close(fig)


def size_label(n: int) -> str:
    return str(n) if n < 100 else rf"$10^{{{round(np.log10(n))}}}$"


def draw_neighbours(pooled: dict, weights: str, usetex: bool):
    """
    Coverage of sums over nearest neighbours, one panel per entry of pooled, label: (pooled
    coverage result, number of trainings). With the kernel in the colour of the entry, without
    it in grey: those replicas keep the collective part and treat the rest as independent.
    """
    labels = list(pooled)
    fig, axs = plt.subplots(
        1, len(labels), figsize=(TEXTWIDTH, 0.4 * TEXTWIDTH), sharey=True, squeeze=False
    )
    shift = 1.1  # with and without the kernel side by side, so that their error bars do not overlap
    # the n_xi labels sit below the lowest coverage
    lowest = min(
        e["neighbours"][s][lvl]
        for d, _ in pooled.values()
        for e in d["observables"][weights].values()
        for s in e["neighbours"]
        for lvl, _, _ in LEVEL_STYLES
    )
    bottom = min(0.2, np.floor(10 * (lowest - 0.15)) / 10)
    for ax, label, color in zip(axs[0], labels, NEIGHBOUR_COLORS):
        d, n_runs = pooled[label]
        per = d["observables"][weights]
        sizes = sorted(per["kernel"]["neighbours"], key=int)
        n = np.array([int(s) for s in sizes])
        # The coverage of independent trainings scatters like independent sums, so the
        # binomial error of the pooled coverage counts the sums of all trainings.
        m = n_runs * np.array([d["neighbour_counts"][s] for s in sizes])
        for variant, c, f in (
            ("kernel", color, 1 / shift),
            ("full" if "full" in per else "diagonal", NO_KERNEL_COLOR, shift),
        ):
            e = per[variant]["neighbours"]
            for lvl, ls, marker in LEVEL_STYLES:
                ax.errorbar(
                    n * f,
                    [e[s][lvl] for s in sizes],
                    yerr=cov.binomial_error(float(lvl), m),
                    color=c,
                    ls=ls,
                    marker=marker,
                    ms=3.5,
                    lw=1.1,
                    elinewidth=0.8,
                    capsize=1.5,
                )
        for lvl, _, _ in LEVEL_STYLES:
            ax.axhline(float(lvl), color="black", lw=0.7, ls=":")
        for s, x in zip(sizes, n):
            if "neighbour_n_xi" in d:
                ax.text(
                    x,
                    bottom + 0.08,
                    rf"$n_\xi = {d['neighbour_n_xi'][s]:.1f}$",
                    ha="center",
                    va="center",
                    fontsize=plt.rcParams["legend.fontsize"],
                )
        # room for the n_xi labels of the outer sizes
        ax.set(
            xscale="log",
            xlim=(n[0] / 2.4, n[-1] * 2.4),
            ylim=(bottom, 1.02),
            xlabel=r"points per sum $n$",
        )
        ax.set_title(label, loc="left", fontsize=FONTSIZE - 1)
        ax.set_title(PROCESS, loc="right", fontsize=FONTSIZE - 1)
        ax.set_xticks(n, [size_label(v) for v in n])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0, 0].set_ylabel("coverage")
    p = pct(usetex)
    handles = [
        tuple(
            plt.Line2D([], [], color=c, lw=1.1) for c in NEIGHBOUR_COLORS[: len(labels)]
        ),
        plt.Line2D([], [], color=NO_KERNEL_COLOR, lw=1.1),
    ]
    handles += [
        plt.Line2D([], [], color="black", lw=1.1, ls=ls, marker=marker, ms=3.5)
        for _, ls, marker in LEVEL_STYLES
    ]
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(
        handles,
        ["with kernel", "without kernel", f"68{p}", f"95{p}"],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0),
        handler_map={tuple: HandlerStacked()},
    )
    return fig


def fig_neighbours(cfg, usetex):
    pooled = {}
    for label, runs in cfg["neighbours"].items():
        missing = [d for d in runs if final_stage(d) != 6]
        if missing:
            raise ValueError(
                f"neighbours needs the kernel of stage 6 on the last stage, not in {missing}"
            )
        pooled[label] = (
            pooled_result(
                runs, final_stage, cfg["n_rep"], cfg["seed"], neighbours=True
            ),
            len(runs),
        )
    for weights in ("relative", "flat"):
        fig = draw_neighbours(pooled, weights, usetex)
        fig.savefig(os.path.join(cfg["out_dir"], f"neighbours_{weights}.pdf"))
        plt.close(fig)


def table(cfg):
    rows = []
    for group, label, _, run_dir in runs_of(cfg["grid"]):
        for tag, stage in zip(STAGE_TITLES, (1, final_stage(run_dir))):
            r = reduce(run_dir, stage)
            res = coverage_result(run_dir, stage, cfg["n_rep"], cfg["seed"])
            per = res["observables"]["relative"]
            variant = observable_variant(per)
            e = per[variant]
            rows.append(
                dict(
                    group=group,
                    loss=label,
                    eval=tag,
                    stage=stage,
                    run_dir=os.path.abspath(run_dir),
                    observable_variant=variant,
                    observable_coverage=res["observables"],
                    median_delta=float(np.median(np.abs(r["delta"]))),
                    p99_delta=float(np.percentile(np.abs(r["delta"]), 99)),
                    pull_width_l=width68(r["t_l"]),
                    pull_width_a=width68(r["t_a"]),
                    cov68=float(np.mean(np.abs(r["pit"] - 0.5) <= 0.683 / 2)),
                    cov95=float(np.mean(np.abs(r["pit"] - 0.5) <= 0.954 / 2)),
                    nll=float(r["nll"]),
                    obs68_bins=e["histogram_bins"]["0.683"],
                    obs68_n100=e["subsets"].get("100", {}).get("0.683"),
                    obs68_n10000=e["subsets"].get("10000", {}).get("0.683"),
                )
            )
    with open(os.path.join(cfg["out_dir"], "table.json"), "w") as f:
        json.dump(rows, f, indent=1)
    print(
        f"{'group':10s} {'loss':16s} {'eval':10s} {'variant':9s} {'med':>8s} {'p99':>8s} {'t_l':>5s} {'cov68':>5s} "
        f"{'cov95':>5s} {'nll':>7s} {'bins':>5s} {'1e4':>5s}"
    )
    for r in rows:
        n4 = "  -  " if r["obs68_n10000"] is None else f"{r['obs68_n10000']:.2f}"
        print(
            f"{r['group']:10s} {r['loss']:16s} {r['eval']:10s} {r['observable_variant']:9s} "
            f"{r['median_delta']:.2e} {r['p99_delta']:.2e} "
            f"{r['pull_width_l']:5.2f} {r['cov68']:5.2f} {r['cov95']:5.2f} {r['nll']:+7.3f} "
            f"{r['obs68_bins']:5.2f} {n4}"
        )


# ------------------------------------------------------------------ driver


def load(path: str) -> dict:
    with open(path) as f:
        user = yaml.safe_load(f) or {}
    unknown = set(user) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"unknown entries in {path}: {sorted(unknown)}")
    return {**DEFAULTS, **user}


def expand_runs(v, what: str) -> list:
    """A run, a list of runs or glob patterns as a list of run directories, the matches of a pattern sorted."""
    runs = []
    for item in [v] if isinstance(v, str) else v:
        if any(c in item for c in "*?["):
            matches = sorted(d for d in glob.glob(item) if os.path.isdir(d))
            if not matches:
                raise ValueError(f"{what}: no run directory matches {item}")
            runs += matches
        else:
            runs.append(item)
    return runs


def one_run(v: str, what: str) -> str:
    """A run directory, or a glob pattern that matches exactly one."""
    runs = expand_runs(v, what)
    if len(runs) != 1:
        raise ValueError(
            f"{what}: {v} matches {len(runs)} run directories, a grid entry needs one"
        )
    return runs[0]


def expand_patterns(cfg: dict) -> dict:
    cfg = dict(cfg)
    if cfg["grid"]:
        cfg["grid"] = {
            group: {
                label: one_run(v, f"grid {group}, {label}")
                for label, v in entries.items()
            }
            for group, entries in cfg["grid"].items()
        }
    if cfg["rank_scan"]:
        cfg["rank_scan"] = {
            r: expand_runs(v, f"rank_scan {r}") for r, v in cfg["rank_scan"].items()
        }
    if cfg["distributions"]:
        cfg["distributions"] = expand_runs(cfg["distributions"], "distributions")
    for key in ("pooled", "neighbours"):
        if cfg[key]:
            cfg[key] = {
                label: expand_runs(v, f"{key} {label}") for label, v in cfg[key].items()
            }
    return cfg


def all_runs(cfg: dict) -> dict:
    """label: run directory for every run in the figure file."""
    runs = {}
    for group, label, _, run_dir in runs_of(cfg["grid"] or {}):
        runs[f"{group}, {label}"] = run_dir
    for rank, v in (cfg["rank_scan"] or {}).items():
        for k, run_dir in enumerate([v] if isinstance(v, str) else v):
            runs[f"rank {rank}, {k}"] = run_dir
    v = cfg["distributions"] or []
    for k, run_dir in enumerate([v] if isinstance(v, str) else v):
        runs[f"distributions, {k}"] = run_dir
    for label, v in (cfg["pooled"] or {}).items():
        for k, run_dir in enumerate(v):
            runs[f"pooled {label}, {k}"] = run_dir
    for label, v in (cfg["neighbours"] or {}).items():
        for k, run_dir in enumerate(v):
            runs[f"neighbours {label}, {k}"] = run_dir
    return runs


def check_runs(cfg: dict):
    """
    Print the last finished stage of every run. The staged curves show this stage, so
    for a run that stopped before stage 4 they show the unconditioned stage-1 prediction.
    """
    for label, run_dir in all_runs(cfg).items():
        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f"run directory {run_dir} of '{label}' not found")
        stage = final_stage(run_dir)
        kernel = kernel_base(run_dir)
        base = kernel if stage == 6 else stage
        note = f" (kernel on stage {base})" if stage == 6 else ""
        if kernel is not None and stage != 6:
            note += f", its kernel on stage {kernel} is not shown"
        if base < 4:
            note += "  WARNING: not conditioned, the staged curves use the stage-1 surrogate"
        elif base < 5:
            note += "  WARNING: no width refit"
        print(f"INFO: {label}: stage {stage}{note}")


def make(cfg: dict, only=None):
    only = set(only or FIGURES)
    cfg = expand_patterns(cfg)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    usetex = setup(FONTSIZE, cfg["usetex"])
    check_runs(cfg)
    needs = {
        "pulls": "grid",
        "calibration": "grid",
        "accuracy": "grid",
        "observables": "grid",
        "table": "grid",
        "rank_scan": "rank_scan",
        "distributions": "distributions",
        "pooled": "pooled",
        "neighbours": "neighbours",
        "toy": "toy",
    }
    jobs = {
        "toy": lambda: __import__("cocoa.figures.toy", fromlist=["make"]).make(
            os.path.join(cfg["out_dir"], "toy_pipeline.pdf")
        ),
        "rank_scan": lambda: fig_rank_scan(cfg),
        "pulls": lambda: fig_pulls(cfg),
        "calibration": lambda: fig_calibration(cfg),
        "accuracy": lambda: fig_accuracy(cfg),
        "distributions": lambda: fig_distributions(cfg, usetex),
        "observables": lambda: fig_observables(cfg, usetex),
        "pooled": lambda: fig_pooled(cfg, usetex),
        "neighbours": lambda: fig_neighbours(cfg, usetex),
        "table": lambda: table(cfg),
    }
    for name in FIGURES:
        if name not in only:
            continue
        if not cfg[needs[name]]:
            print(f"INFO: skipping {name}, no '{needs[name]}' entry")
            continue
        print(f"INFO: {name}", flush=True)
        jobs[name]()
    print(f"INFO: figures written to {cfg['out_dir']}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Figures of the CoCoA paper from cocoa-run directories"
    )
    parser.add_argument(
        "figures", help="yaml file with the runs, see configs/figures.yaml"
    )
    parser.add_argument(
        "--only", default=None, help=f"comma-separated subset of {', '.join(FIGURES)}"
    )
    args = parser.parse_args(argv)
    make(load(args.figures), None if args.only is None else args.only.split(","))


if __name__ == "__main__":
    main()
