"""
Training curves of a run.

    cocoa-history results/<run>

Plots training and validation loss against the epoch for every trained stage into
results/<run>/history.pdf. For every stage it prints the best validation epoch and how
much the best validation loss still fell during the last 20% of the epochs. With the
one-cycle schedule the best epoch is almost always near the end, so this gain is the
number to look at: above about 0.02 per point the loss was still falling.
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cocoa.io import STAGE_NAMES  # noqa: E402


def read_history(path: str) -> dict:
    data = np.genfromtxt(path, delimiter=",", names=True)
    return {k: np.atleast_1d(data[k]) for k in data.dtype.names}


def histories(run_dir: str) -> list:
    """(stage, label, history) for every history file of the run, in stage order."""
    out = []
    for stage in range(1, 6):
        for path in sorted(
            glob.glob(os.path.join(run_dir, f"stage{stage}", "history*.csv"))
        ):
            name = os.path.basename(path)[len("history") : -len(".csv")].lstrip("_")
            label = f"stage {stage}, {STAGE_NAMES[stage]}" + (
                f", restart {name}" if name else ""
            )
            out.append((stage, label, read_history(path)))
    return out


def report(label: str, h: dict, late: float = 0.2, threshold: float = 0.02) -> str:
    """
    Best validation epoch and the gain of the best validation loss during the last 20% of
    the epochs. With the one-cycle schedule the best epoch is almost always near the end,
    so the gain is the useful number: above about 0.02 per point, which corresponds to
    a 2% change of the widths, the loss was still falling and more epochs may help.
    """
    valid, epoch = h["valid_loss"], h["epoch"]
    ok = np.isfinite(valid)
    n = int(epoch[-1]) + 1
    best = int(epoch[ok][np.argmin(valid[ok])])
    early = ok & (epoch < (1.0 - late) * n)
    gain = np.min(valid[early]) - np.min(valid[ok]) if early.any() else np.nan
    flag = "  <- still falling, more epochs may help" if gain > threshold else ""
    return (
        f"{label}: best validation loss {np.min(valid[ok]):+.5f} at epoch {best + 1} of {n}, "
        f"gain in the last {int(100 * late)}% of epochs {gain:.4f}{flag}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Plot the training curves of a cocoa-run directory"
    )
    parser.add_argument("run_dir")
    args = parser.parse_args(argv)

    items = histories(args.run_dir)
    if not items:
        raise FileNotFoundError(f"no history files in {args.run_dir}")
    stages = sorted({s for s, _, _ in items})
    fig, axs = plt.subplots(
        1, len(stages), figsize=(4.2 * len(stages), 3.6), squeeze=False
    )
    for ax, stage in zip(axs[0], stages):
        for k, (_, label, h) in enumerate(i for i in items if i[0] == stage):
            epoch = h["epoch"] + 1
            ok = np.isfinite(h["valid_loss"])
            ax.plot(epoch, h["train_loss"], color=f"C{k}", lw=1.0, ls="--")
            ax.plot(
                epoch[ok],
                h["valid_loss"][ok],
                color=f"C{k}",
                lw=1.2,
                label=label.split(", ")[-1],
            )
            best = np.nanargmin(h["valid_loss"])
            ax.plot(epoch[best], h["valid_loss"][best], "o", color=f"C{k}", ms=4)
            print(report(label, h))
        lo = min(
            np.nanmin(h[k])
            for s, _, h in items
            if s == stage
            for k in ("train_loss", "valid_loss")
        )
        hi = max(
            np.nanpercentile(h[k], 90)
            for s, _, h in items
            if s == stage
            for k in ("train_loss", "valid_loss")
        )
        ax.set(
            xlabel="epoch",
            ylabel="loss per point",
            title=f"stage {stage}: {STAGE_NAMES[stage]}",
            ylim=(lo - 0.05 * (hi - lo), hi),
        )
        ax.legend(
            fontsize=8,
            frameon=False,
            title="solid valid, dashed train",
            title_fontsize=8,
        )
    fig.tight_layout()
    out = os.path.join(args.run_dir, "history.pdf")
    fig.savefig(out)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
