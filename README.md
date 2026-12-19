# Reproduction code — "A New Look at Restricted Boltzmann Machines"

This repository reproduces every figure and table of the paper

> Nico Piatkowski. *A New Look at Restricted Boltzmann Machines.* AAAI-27.

The camera-ready version of the paper is included as [`paper.pdf`](paper.pdf).

It is Python (NumPy / SciPy / scikit-learn / Matplotlib) on top of
[`pxpy`](https://pypi.org/project/pxpy/), our library for discrete Markov random
fields, and needs no GPU; everything runs in about 15 minutes, except the
trained-RBM baselines of Table 3, which take about 20 minutes (hyperparameter
grids for exact-gradient ML and CD-1 over 6 sample sizes x 20 draws).

## Contents

| File | Purpose |
|------|---------|
| `rbm_universal.py` | The explicit construction (Definition 1), closed-form marginal, gauge reduction, and the `pxpy` cross-check (`build_pxpy_model`, `rbm_marginal_pxpy`): the RBM built as a pairwise Markov random field, with exact log-partition and scores by enumeration, to *verify* that the construction is a bona-fide RBM. |
| `rbm_kde.py` | The training-free Parzen-RBM estimator: `fit`, K-ary fit/complete, kernel (Nadaraya–Watson) readout, Gibbs sampling, CV selection. Also the conventionally trained baselines: exact-gradient maximum likelihood (`train_rbm_ml`, L-BFGS, small `n` only), CD-k (`train_rbm_cd`) and the exact marginal of an arbitrary RBM (`rbm_marginal`). |
| `experiments.py` | Construction experiments → `conv.pdf`, `two_scale.pdf`, `exact_check.tex`, `support_check.tex`. Also defines the figure style shared by both scripts. |
| `experiments_kde.py` | Estimator experiments → bias–variance, digits, MNIST, faces, COIL-100, CIFAR-10, free-sampling diagnostics, the first-order gap (exact RBM vs. the Hamming KDE of Eq. 4), and the comparison with a tuned Hamming KDE and trained RBMs (exact ML, CD-1, Parzen-initialised ML). |

## Requirements

```
python >= 3.10
numpy, scipy, scikit-learn, matplotlib, pillow, pxpy >= 1.8.2
```
`pip install -r requirements.txt`

`pxpy` is built from source on installation, so a C++ compiler with OpenMP
(g++ or clang on Linux and macOS, MSVC on Windows) is required. Version 1.8.2
or later is needed for sampling by annealed importance sampling
(`pxpy.sample(..., method='ais')`).

Optional: a LaTeX installation with the `newtx` fonts (e.g. TeX Live). If
`latex` is on the path, figure labels are typeset by LaTeX in the paper's fonts
and embedded as Type 1; otherwise Matplotlib falls back to a TrueType
sans-serif font. The numbers are the same either way.

## Compute environment

All experiments are CPU-only (no GPU). The NumPy / SciPy code is
single-threaded; `pxpy` runs its samplers on all cores through OpenMP (set
`OMP_NUM_THREADS=1` for one core). The suite runs in
about 15 minutes (most of it the CIFAR-10, MNIST and COIL-100 experiments) plus
about 20 minutes for the trained-RBM baselines (Table 3). Every number in the
paper reproduces on:

- **CPU:** AMD Ryzen Threadripper PRO 5975WX (32 cores / 64 threads, x86-64),
  a single core used
- **Memory:** 121 GiB RAM
- **OS:** Ubuntu 26.04.1 LTS (Linux kernel 7.0.0)
- **Python:** 3.14.4
- **Libraries:** NumPy 2.3.5, SciPy 1.18.1, scikit-learn 1.9.1,
  matplotlib 3.11.2, pillow 12.1.1
- **LaTeX (figure labels only):** TeX Live 2025

The reported fit times (last row of Table 3, MNIST construction time) are
wall-clock measurements and vary between runs, by about one percent for the
Table 3 means.

Results are deterministic under fixed NumPy seeds, except the free-sampling
diagnostics, whose `pxpy` samplers run one random stream per thread and so
depend on the number of threads; the exact-inference checks agree with the
closed form to machine precision independent of platform.

## Running

From this directory (so the modules are importable):

```bash
python experiments.py        # construction verification: Table 2 (top/bottom), Figure 2
python experiments_kde.py    # estimator: Table 3, Figures 3 and 4, digits scores, free-sampling diagnostics
```

All outputs are written to `results/` (created on first run). Randomness uses
fixed NumPy seeds and a fixed `pxpy` seed; the exact-inference checks agree
with the closed form to machine precision on every run.

## Datasets (fetched automatically on first use, except MNIST)

- **sklearn digits**, **Olivetti faces** — downloaded by scikit-learn.
- **CIFAR-10**, **COIL-100** — downloaded over HTTPS into `data/` on first run.
- **MNIST** — expected as the Keras-format archive `data/mnist.npz` or at
  `~/.keras/datasets/mnist.npz` (the standard Keras cache path); if absent, the
  MNIST experiment is skipped, Figure 4 is not written, and everything else
  still runs.

No dataset contains personal data; the face set is the standard anonymised
Olivetti research benchmark.

## Paper ↔ output map

| Paper item | Produced by | Output |
|------------|-------------|--------|
| Table 2 (exact & support-only checks) | `experiments.py` | `exact_check.tex`, `support_check.tex` |
| Figure 2 (KL/TV vs C; two-scale) | `experiments.py` | `conv.pdf`, `two_scale.pdf` |
| Figure 3 (bias–variance) | `experiments_kde.py` | `kde_biasvariance.pdf` |
| Table 3, columns Parzen RBM / Laplace / Bernoulli / *p* | `experiments_kde.py` (`exp_bias_variance`) | `kde_table.tex` |
| Table 3, columns Hamming KDE / ML / CD-1 / Parzen+ML and the fit-time row | `experiments_kde.py` (`exp_trained_baselines`) | `kde_trained.tex`, `results_kde.json` (`trained_baselines`: selected hyperparameters, Wilcoxon p-values) |
| Digits pseudo-log-likelihoods (§ Real data: digits and MNIST) | `experiments_kde.py` (`exp_digits`) | `kde_digits.tex` |
| TV between the exact RBM and its first-order form (§ Against a plain KDE and trained RBMs) | `experiments_kde.py` (`exp_first_order_gap`) | console + `results_kde.json` (`first_order_gap`) |
| Figure 4 (inpainting: digits/MNIST/faces/COIL/CIFAR) | `experiments_kde.py` (`fig_inpainting`) | `kde_inpaint.pdf`, composed from the per-data-set panels `inpaint_*.npz` |
| Free-sampling / base-measure diagnostics (§ Limitations, Improving the prior) | `experiments_kde.py` | console + `kde_samplers.tex`, `kde_prior.*` |
| K-ary construction check (§ The construction is exact) | `experiments_kde.py` | console (`max_abs_err`) |

## The `pxpy` back-end

The experiments use three things of [`pxpy`](https://pypi.org/project/pxpy/)
(`pip install pxpy`; native core `pxpy.nat`):

- `nat.model(cliques, nstates, inference="exact")` with `nat.weights`: the RBM
  as a pairwise MRF, one edge clique per visible-hidden pair and one singleton
  clique per bias. A clique's weight block is stored first member fastest.
- `nat.infer(model, task="partition")` and `nat.score(model, states)`: the exact
  log-partition and the log-potential `<w, phi(x)>`, for variables of any
  cardinality (the K-ary check uses 3-state visible units).
- `pxpy.sample(model, count, method=...)`: free samples by Gibbs sampling
  (`"gibbs"`, `num_repetitions` sweeps per sample) and by annealed importance
  sampling with the single-site or the clique-block kernel (`"ais"`,
  `"ais_block"`: `budget` chains over `engine_opt` temperatures). AIS samples
  are final chain states drawn in proportion to their importance weights, so
  rows can repeat; `results_kde.json` records the number of distinct samples.

Figures are drawn at their printed size with 9.5pt labels, so the paper
includes them unscaled; the generated PDFs contain no Type-3 fonts.
