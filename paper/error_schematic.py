"""
Schematic of what the four steps describe, for the error e(x) = A_true(x) - A_NN(x) of a surrogate.
The error is a collective part, smooth on large scales, plus a local part with a short
correlation length. Every panel shows the same error.

    1 surrogate            the error alone
    2 width                its size, a band without shape
    3 conditioning         the collective part is removed, the band shrinks
    4 local correlations   replicas drawn with the kernel of the local part

usage: python paper/error_schematic.py OUT.pdf [XI SEED], paper: 0.03 4
The style is the one of cocoa-figures (cocoa installed, LaTeX with Charter if available).
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cocoa.figures.style import FONTSIZE, TEXTWIDTH, setup  # noqa: E402

setup(FONTSIZE, "auto")

XI = float(sys.argv[2]) if len(sys.argv) > 2 else 0.03       # correlation length of the local part
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 4
LOCAL = 0.22                                                    # size of the local part
rng = np.random.default_rng(SEED)
x = np.linspace(0, 1, 800)


def smooth_draws(n):
    """Draws of a Gaussian process with correlation length XI and unit variance."""
    c = np.exp(-0.5 * (x[:, None] - x[None, :]) ** 2 / XI ** 2)
    return np.linalg.cholesky(c + 1e-8 * np.eye(len(x))) @ rng.standard_normal((len(x), n))


collective = 0.75 * np.sin(2 * np.pi * 1.4 * x + 0.5) + 0.25 * np.sin(2 * np.pi * 0.6 * x + 2.0)
draws = smooth_draws(4)
local = LOCAL * draws[:, 0]
error = collective + local
sigma = np.sqrt(np.convolve(error ** 2, np.ones(120) / 120, mode="same"))   # local rms, as a width head learns
sigma[:60], sigma[-60:] = sigma[60], sigma[-61]
replicas = LOCAL * draws[:, 1:]

c_sig, c_cond, c_loc = "#e07b00", "#8a3ab9", "#1f5fbf"
fig, axs = plt.subplots(1, 4, figsize=(TEXTWIDTH, 0.22 * TEXTWIDTH), sharey=True,
                        gridspec_kw=dict(wspace=0.06, left=0.035, right=0.995))
titles = ["1 surrogate", "2 width", "3 conditioning", "4 local correlations"]
for j, ax in enumerate(axs):
    ax.set_title(titles[j])
    ax.axhline(0, color="grey", lw=0.4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.45, 1.45)
    ax.set_xlabel("$x$")
axs[0].set_ylabel(r"$A_\text{true} - A_\text{NN}$")

axs[0].plot(x, error, color="black", lw=1.0)
axs[1].fill_between(x, -sigma, sigma, color=c_sig, alpha=0.35, lw=0)
axs[1].plot(x, error, color="black", lw=1.0)
axs[2].plot(x, error, color="black", lw=0.8, ls="--", alpha=0.3)
axs[2].fill_between(x, -LOCAL, LOCAL, color=c_cond, alpha=0.3, lw=0)
axs[2].plot(x, local, color="black", lw=1.0)
axs[3].fill_between(x, -LOCAL, LOCAL, color=c_cond, alpha=0.3, lw=0)
for k in range(replicas.shape[1]):
    axs[3].plot(x, replicas[:, k], color=c_loc, lw=0.8)
axs[3].plot(x, local, color="black", lw=1.0)
fig.savefig(sys.argv[1])
