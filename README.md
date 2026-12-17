<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo_dark.png">
    <img src="docs/logo.png" alt="CoCoA" width="420">
  </picture>
</p>

<h3 align="center">Calibrated Observables from Correlated Amplitude Surrogates</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2612.25304"><img src="https://img.shields.io/badge/arXiv-2612.25304-b31b1b.svg" alt="arXiv"></a>
  <a href="https://pytorch.org"><img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch"></a>
  <a href="https://github.com/psf/black"><img src="https://img.shields.io/badge/code%20style-black-000000.svg" alt="Code style: black"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

We learn the error of a trained neural surrogate for scattering amplitudes from its own training residuals, including its correlations across phase space, and condition the collective part of the error on these residuals.
This removes the learnable bias of the surrogate, and the remaining uncertainty is calibrated per phase-space point and propagates to histogram bins and sums of many events.
The reference process is the loop-induced $gg \to \gamma\gamma g$.

## Install

```bash
git clone https://github.com/NinaElmer/cocoa.git
cd cocoa
pip install .
```

This installs the `cocoa` package and the commands `cocoa-run`, `cocoa-coverage`, `cocoa-kernel-check`, `cocoa-history` and `cocoa-figures`.
The runcards in `configs/` and the scripts in `paper/` stay in the repository, so all commands below are run from its root.
Everything runs on a GPU if one is available (`device: auto`), and on the CPU otherwise.

## Data

The $\mathrm{gg} \to \gamma\gamma \mathrm{g}$ dataset of the paper will be published on Zenodo.
Until then, it is available from the authors upon request.

The data file is a NumPy array of shape `(n_events, 21)`.
The first 20 columns are the four-momenta $(E, p_x, p_y, p_z)$ of $\mathrm{gg} \to \gamma\gamma \mathrm{g}$ in this order, the last column is the squared amplitude.
The runcards expect it at `data/gg2aag.npy`.
The order of the rows defines the split.
With `data.split_fractions: [0.7, 0.2, 0.1]` in `configs/paper.yaml`, the first 70% are training rows, the next 20% test rows and the last 10% validation rows.

## Stages and the steps of the paper

The paper describes the method in four steps.
The code runs it in six stages, so that the three parts of step 3 can be run and checked one at a time, and `cocoa-run` executes the stages listed in `stages` of the runcard.

| stage | paper step | what | trained on | output |
|---|---|---|---|---|
| 1 surrogate | 1 surrogate | single MLP or ensemble with the correlated loss of rank $R$ ($R=0$: heteroscedastic loss) | $\ell_i$ | $\mu_{im}$, $\sigma_{im}$, $\rho_{im}$, $u_{ima}$ per member $m$ |
| 2 width | 2 width | width network on the residuals $r_i = \ell_i - \bar\mu_i$ of the trained surrogate, the member average $\bar\mu_i$ | $r_i$ | $\sigma_i$ |
| 3 correlations | 3 conditioning | correlation network with the correlated loss, $\bar\mu$ and $\sigma$ fixed, best of several restarts | $r_i$ | $F_{ia} = \sigma_i \rho_i u_{ia}$ |
| 4 conditioning | 3 conditioning | Gaussian posterior of the latent vector shared by all points, no trainable parameters | $r_i$ | $\mu_i = \bar\mu_i + F_{ia} \hat z_a$, $F_{ia}'$ |
| 5 width refit | 3 conditioning | new width network on the corrected residuals | $r_i'$ | $\sigma_i'$ |
| 6 kernel | 4 local correlations | kernel of the local correlations of the independent part, on top of the last finished stage, only lengths are fitted | pairs of close $r_i'$ | $\xi_k$ |

The standardised log-amplitude $\ell$ of the paper is called `y` in the code, and the prediction $\ell_\text{NN}$ is `mu`.
The runcard section `predictor` configures the surrogate of stage 1, `heads` the width, correlation and refit networks of stages 2, 3 and 5, and `kernel` stage 6.
All fits use the training split.
The validation split only selects the best epoch and the best restart.
Stage 6 is not part of the default `stages`, add it with `-o stages=1,2,3,4,5,6` or run it on a finished run (below).

### Held-out training rows

On the points it was trained on, the surrogate is more accurate than between them, and widths learned from these residuals are too small on new points, most of all where the training data are sparse.
With `data.head_fraction` > 0, the last part of the training rows is held out.
The stages that shape the prediction use the fit rows, the stages that set the quoted uncertainty the held-out rows, whose residuals the prediction has not seen:

| | rows |
|---|---|
| preprocessing | all training rows |
| stages 1-4: surrogate, width, correlations, conditioning | the first `1 - head_fraction` of the training rows, saved as the split `fit` for stages 1-3 |
| stages 5-6: width refit, kernel, and all outputs called `train` | the held-out rows |

The correction of stages 3 and 4 needs many points, on the held-out rows alone the correlation network overfits.
With held-out rows the quoted width is the refit of stage 5, also for the heteroscedastic loss, and the kernel sits on stage 5.

```bash
cocoa-run configs/mlp.yaml -o data.head_fraction=0.2 -o stages=1,2,3,4,5,6
cocoa-run configs/mlp.yaml -o from_run=results/<run> -o stages=2,3,4,5,6   # new stages 2-6 on a surrogate with held-out rows
```

A stage 1 without outputs on the fit rows is evaluated there from its saved weights when stage 2 runs.
With the default `head_fraction: 0` all stages use all training rows, as before.
For the same number of gradient steps as without held-out rows, scale `predictor.epochs` by `1 / (1 - head_fraction)`.
The 6250 epochs of the paper are 5000 epochs scaled in this way.

## Reproducing the paper

`configs/paper.yaml` holds the settings of all runs in the paper, with every entry given.
The rank scan trains five seeds for each rank of the training loss:

```bash
for R in 0 1 2 4 8 16 32 64 128 256; do for S in 1 2 3 4 5; do
  cocoa-run configs/paper.yaml -o predictor.rank=$R -o seed=$S -o run_name=paper_r${R}_s${S}
done; done
cocoa-figures configs/figures.yaml
```

Every run has all six stages, and the correlation network has rank 128 for every rank of the training loss, also for the heteroscedastic loss.
`configs/figures.yaml` takes these runs from `results/` by their names.
Further figures and numbers of the paper are made by the scripts in `paper/`, see `paper/README.md`.

## Usage

```bash
cocoa-run configs/mlp.yaml                          # single MLP, all stages
cocoa-run configs/ensemble.yaml                     # ensemble of 10 independent MLPs
cocoa-run configs/mlp.yaml -o predictor.rank=0      # heteroscedastic loss
cocoa-run configs/mlp.yaml -o predictor.layers=6 -o predictor.units=256
```

Every runcard entry can be overridden with `-o section.key=value`, values are parsed as yaml, and unknown entries are an error.
Stages are given as a comma-separated list, `-o stages=2,3,4,5`. Lists in brackets need quotes, `-o 'stages=[2,3,4,5]'`, since zsh and bash treat brackets as file patterns.
All entries and their defaults are listed in `cocoa/config.py`.

Stages can be run separately.
A continued run takes the data and predictor sections, the surrogate, from its own `params.yaml`, so all stages see the same data and preprocessing.
Rerunning stages in an existing run directory removes the old outputs of these and all later stages, including their coverage files.
To keep the old stages for comparison, use `from_run`, which starts a new run directory.

```bash
cocoa-run configs/mlp.yaml -o stages=1                                  # only the surrogate
cocoa-run configs/mlp.yaml -o run_dir=results/<run> -o stages=2,3,4,5   # continue this run
cocoa-run configs/mlp.yaml -o from_run=results/<run> -o stages=3,4,5 -o heads.rank=8
                                                                          # new run, stages 1 and 2 copied from <run>
cocoa-run configs/mlp.yaml -o run_dir=results/<run> -o stages=6         # kernel on the last finished stage
```

Coverage in amplitude space and in observable space, for any stage:

```bash
cocoa-coverage results/<run>                  # last finished stage
cocoa-coverage results/<run> --stage 1        # uncertainties of the surrogate as trained
cocoa-coverage results/<seed1> results/<seed2> ... --out coverage_pooled.json
```

Several independent trainings are pooled, which is what tests correlated uncertainties in large sums.
For stage 6, `cocoa-coverage` adds the variant `kernel`.

The kernel matters for close points, where no truth is known.
`cocoa-kernel-check` tests it against a pseudo-truth, a surrogate trained on far more data, at points moved away from test events in every phase-space direction (rotations of the final state, azimuth, energy sharing, $\hat s$, rapidity), and for sums over clouds of close points:

```bash
cocoa-kernel-check results/<run> results/<pseudo_truth_run>   # writes kernel_check.json into <run>
```

Training curves of all stages, to check whether the number of epochs was sufficient:

```bash
cocoa-history results/<run>                   # writes history.pdf, prints the late gain of the loss per stage
```

Every stage also writes `history.csv` with the training and validation loss, learning rate and time per epoch.

## Figures

The figures and the results table are made from run directories, further figures of the paper by the scripts in `paper/`:

```bash
cocoa-figures configs/figures.yaml                        # everything listed in the file
cocoa-figures configs/figures.yaml --only accuracy,pulls  # a subset
```

`configs/figures.yaml` lists the runs of `configs/paper.yaml` for each figure: one training per surrogate for pulls, calibration, accuracy, observable coverage and the table, all seeds per rank for the rank scan, and the seeds of the heteroscedastic and the rank-128 surrogate for the distributions, the pooled coverage and the sums over nearest neighbours.
Every run is shown with its uncertainties as trained (stage 1) and staged (its last finished stage, the kernel stage 6 for the runs of the paper).
Coverage is read from `coverage_stage<N>.json` in the run directory, and computed and stored there if it is missing.
The figures are drawn at their printed size with Charter and LaTeX, so they go into the paper with `\includegraphics{...}` and no width.

| figure | file | code |
|---|---|---|
| accuracy against the rank $R$, before and after conditioning | `rank_scan.pdf` | `fig_rank_scan` in `cocoa/figures/paper.py` |
| pulls in $\ell$ and $A$ | `pulls_l.pdf`, `pulls_a.pdf` | `fig_pulls` |
| pointwise coverage | `calibration.pdf` | `fig_calibration` |
| $\vert\Delta\vert$ of stage-1 and conditioned surrogates | `accuracy.pdf` | `fig_accuracy` |
| distributions with pulls per bin of all seeds, kernel stage 6 | `distributions.pdf` | `fig_distributions` |
| coverage of bins and sums | `observables_relative.pdf`, `observables_flat.pdf` | `fig_observables` |
| coverage pooled over trainings | `pooled.pdf` | `fig_pooled` |
| coverage of sums over nearest neighbours, with and without the kernel | `neighbours_relative.pdf`, `neighbours_flat.pdf` | `fig_neighbours` |
| results table | `table.json` | `table` |
| 1D illustration of the stages, not in the paper | `toy_pipeline.pdf` | `cocoa/figures/toy.py` |

## Outputs

```
results/<date>_<time>_<run_name>/
  params.yaml           runcard with all defaults filled in
  preprocessing.npz     input and target standardisation (training split only), data file, split boundaries
  targets.npz           standardised log-amplitudes y of every split
  stage1/               model.pt, history.csv, config.yaml, {train,valid,test}.npz
  stage2/               sigma.pt, history.csv, ...
  stage3/               corr.pt, history_<restart>.csv, restarts.csv, ...
  stage4/               latent.npz with zhat, Lambda and its Cholesky factor
  stage5/               refit.pt, history.csv, ...
  stage6/               kernel.npz with the lengths, kernel.csv with the lengths in physical units
  coverage_stage<N>.json and figures, written by cocoa-coverage
  kernel_check.json     written by cocoa-kernel-check
```

Every `{split}.npz` holds the predictive model of the stage on that split, in the standardised space $y = (\log A - y_\text{mean})/y_\text{std}$:
`mu` and `logs2` $= \log\sigma^2$, and `factor` $F_{ia}$ from stage 3 on, so that the covariance is $\delta_{ij}(\sigma_i^2 - \sum_a F_{ia}^2) + \sum_a F_{ia} F_{ja}$.
Stage 1 has one column per member, with `rho` and, for the splits in `predictor.save_loadings`, the loadings `loading`.
`cocoa.io.load_run(run_dir, stage, split)` returns all of it together with the true values and the four-momenta, and `cocoa.io.load_stage` the raw arrays.
`cocoa.io.load_surrogate(run_dir)` returns the trained surrogate of stage 1 as a function from four-momenta to amplitudes, which evaluates only the mean column of the last layer.
`cocoa.model.load_predictive(run_dir, stage)` returns the predictive model of any stage, `mu`, `logs2` and `factor`, as a function of four-momenta.

## Propagation to observables

A replica $r$ is one possible surrogate, a smooth function of phase space that can be evaluated at any point,

$$
\ell^{(r)}(x) = \ell'_\text{NN}(x) + \sum_{a=1}^{R} F'_a(x) z_a^{(r)} + \sqrt{D'(x)} g^{(r)}(x) , \qquad z_a^{(r)} \sim \mathcal{N}(0,1) ,
$$

with the prediction $\ell_\text{NN}'$, the factors $F_a'$ and the independent variance $D' = \sigma'^2 - \sum_a F'^2_a$ of the stage the kernel is built on (the width refit of stage 5 in the paper), one latent vector $z^{(r)}$ for all events, and one draw $g^{(r)}$ of a Gaussian process with unit variance and the kernel of stage 6.
The kernel is Gaussian in the physical coordinates $u_k$ of an event, the logarithms of the invariants $s_{kl}/\hat s$, $\log \hat s$, the rapidity $y_{01}$ of the partonic system and the azimuth $\phi_2$ of the first photon as $(\cos\phi_2, \sin\phi_2)$,

$$
\langle g(x) g(x') \rangle = K(x, x') = \exp\Big( -\frac{1}{2} \sum_k \frac{(u_k - u'_k)^2}{\xi_k^2} \Big) ,
$$

and its lengths $\xi_k$ are fitted with the bivariate normal likelihood of pairs of close training residuals.
The process is drawn with random Fourier features, $g^{(r)}(x) = \sum_m \psi_m(x) \nu_m^{(r)}$, with the features $\psi_m$ fixed for the run and the weights $\nu_m^{(r)} \sim \mathcal{N}(0,1)$ drawn per replica.
Every replica is mapped to amplitudes exactly, $A^{(r)} = \exp(s_\text{train} \ell^{(r)} + \mu_\text{train})$, any observable is evaluated on every replica, and the replica quantiles give its uncertainty:

```python
from cocoa.model import Replicas
reps = Replicas("results/<run>", seed=0)
log_a = reps.log_amplitude(momenta, range(100))   # [n_events, 100], the same functions in every call
```

A stage without the kernel, such as the uncertainties as trained, is propagated with its own factors and independent noise at every event in place of $g^{(r)}$, and replica $r$ of an ensemble of $M$ networks uses member $m = r \bmod M$.

`cocoa-coverage` tests this for sums $T = \sum_i c_i A_i$ over 20 equal-population bins each of $p_{T,\gamma_1}$, $p_{T,\gamma_2}$, $m_{\gamma\gamma}$ and $p_{T,j}$, and over disjoint random subsets of $n = 1, 10, \dots, 10^4$ events, at most 300 for each $n$, with flat weights $c_i = 1$ and relative weights $c_i = 1/A_{0,i}$.
Here $A_0 = \exp(s_\text{train} \ell_\text{NN} + \mu_\text{train})$ is the median of the predictive distribution, which differs from its mean $A_\text{NN}$ by relative corrections of order $w^2$, with $w = s_\text{train} \sigma_\ell$.
The relative weights correspond to events unweighted with the surrogate, where parton densities and phase-space factors cancel.
Since the subsets of one size share no event, their coverages are independent for a given training, and for a calibrated model the coverage of $m$ sums scatters about the nominal level $l$ by $\sqrt{l(1-l)/m}$.
Besides the replicas above (variant `kernel`), the coverage files hold the variants `full`, with independent noise in place of $g^{(r)}$, and `diagonal`, with the whole width independent, which show what the local and the collective correlations change.

## Layout

```
cocoa/run.py           runcard driver (cocoa-run)
cocoa/config.py        runcard defaults and overrides
cocoa/stages.py        the six stages and the four steps of the paper
cocoa/data.py          data loading, splits, preprocessing
cocoa/nets.py          MLP and ensemble of independent MLPs
cocoa/likelihood.py    heteroscedastic and low-rank correlated Gaussian likelihood, conditioning
cocoa/training.py      training loop with the best validation epoch
cocoa/io.py            run directory layout and loading of outputs
cocoa/coverage.py      replica propagation and coverage (cocoa-coverage)
cocoa/kernel.py        kernel of the local correlations: physical coordinates, pair likelihood, random Fourier features
cocoa/model.py         predictive model of any stage at new points, replicas as functions of phase space
cocoa/kernel_check.py  test of the kernel against a pseudo-truth at close points (cocoa-kernel-check)
cocoa/history.py       training curves (cocoa-history)
cocoa/figures/         paper figures and table (cocoa-figures), toy illustration
configs/               runcards, paper.yaml with the settings of the paper, figures.yaml with its figures
paper/                 further figures and numbers of the paper
tests/                 unit tests, an end-to-end run and the coverage closure test
```

## Tests

To work on the code, install it in editable mode with the test dependencies:

```bash
pip install -e ".[test]"
pytest
```

The code is formatted with [black](https://github.com/psf/black), run `black .` before committing.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{Elmer:2026wqq,
    author = "Elmer, Nina and Winterhalder, Ramon",
    title = "{Calibrated Observables from Correlated Amplitude Surrogates}",
    eprint = "2612.25304",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    reportNumber = "TIF-UNIMI-2026-22",
    month = "12",
    year = "2026"
}
```

GitHub also shows this citation under *Cite this repository*, from `CITATION.cff`.

## License

MIT, see `LICENSE`.
