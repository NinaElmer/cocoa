# Paper

Figures and numbers of the paper *Calibrated Observables from Correlated Amplitude Surrogates* that the commands of the `cocoa` package do not make by themselves.
Run them from the repository root with the package installed and the runs of `configs/paper.yaml` in `results/`, named `paper_r<R>_s<S>` (see the main README).

| in the paper | how |
|---|---|
| training and replica settings | `configs/paper.yaml` |
| the four steps, as a diagram | drawn in TikZ in the paper |
| schematic of the error after each step | `python paper/error_schematic.py error_schematic.pdf 0.03 4` |
| accuracy against the rank, and the medians, 99% quantiles and per-point coverage quoted for it | `cocoa-figures configs/figures.yaml --only rank_scan`, which prints the numbers |
| accuracy, pointwise coverage, amplitude pulls and relative uncertainty of one training | the quantities of `cocoa.figures.paper.reduce`, drawn with a notebook that is not yet in this repository |
| kinematic distributions | `cocoa-figures configs/figures.yaml --only distributions` |
| correlation lengths, $n_\xi$ and the growth of the variance of the sum of all test points through the kernel | `python paper/kernel_lengths.py results/*_r0_s? results/*_r128_s?` |
| coverage of bins and sums of one training | `cocoa-coverage results/<run>`, drawn with the notebook above |
| coverage of bins and sums averaged over the five trainings | `coverage_stage6.json` of every run, or `cocoa-figures configs/figures.yaml --only pooled` |
| effective number of points $n_\text{eff}$ of the random sums | `python paper/neff.py results/*_r128_s?` |
| coverage of sums over nearest neighbours | `cocoa-figures configs/figures.yaml --only neighbours` |
| cost of collective residual patterns under the correlated loss, median $\rho_\theta$ | `python paper/curvature.py results/*_r128_s?` |
