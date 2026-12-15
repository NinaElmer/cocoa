"""
Common matplotlib style. Figures are drawn at their printed size, so FONTSIZE is the
size in the PDF. Include them at natural size (no width option), then the axis labels
are one point below the 11pt caption text and the legends one point smaller still.
"""

import shutil

import matplotlib.pyplot as plt

TEXTWIDTH = 426.8 / 72.27  # \textwidth of the SciPost class in inches
FONTSIZE = 10


def setup(fontsize: int = FONTSIZE, usetex="auto"):
    """usetex: True, False or "auto" (LaTeX if it is installed)."""
    if usetex == "auto":
        usetex = shutil.which("latex") is not None
    plt.rc("font", family="serif", size=fontsize, serif="Charter")
    plt.rc("text", usetex=bool(usetex))
    if usetex:
        plt.rc(
            "text.latex",
            preamble=r"\usepackage{amsmath}\usepackage[bitstream-charter]{mathdesign}",
        )
    # titles 0.4 em above the frame, as in the figures drawn at 18 pt and scaled down in the paper
    plt.rc(
        "axes",
        titlesize=fontsize,
        labelsize=fontsize,
        linewidth=0.6,
        titlepad=0.4 * fontsize,
    )
    for ax in ("xtick", "ytick"):
        plt.rc(ax, labelsize=fontsize)
        plt.rc(f"{ax}.major", width=0.6, size=3)
        plt.rc(f"{ax}.minor", width=0.4, size=1.8)
    plt.rc("legend", fontsize=fontsize - 1, frameon=False, handlelength=1.8)
    plt.rc("savefig", bbox="tight", pad_inches=0.02)
    return bool(usetex)


def pct(usetex: bool) -> str:
    """Percent sign for labels, escaped for LaTeX."""
    return r"\%" if usetex else "%"
