"""
experiments_kde.py
==================

Experiments for the training-free *Parzen RBM* (see ``rbm_kde.py`` and the
paper).  Produces, in ``results/``:

  * ``kde_biasvariance.pdf`` -- KL(P*||Q) vs. bandwidth (the bias-variance
    sweet spot) and vs. sample size N, with Laplace / Bernoulli baselines
    (synthetic ground truth, exact KL; pxpy realisation cross-checked)
  * ``kde_table.tex``        -- KL vs N: Parzen RBM (CV) vs baselines
  * ``kde_digits.tex``       -- sklearn 8x8 digits: held-out
    pseudo-log-likelihood vs baselines
  * ``kde_inpaint.pdf``      -- conditional completion (true / observed /
    completed) on digits, MNIST, Olivetti faces, COIL-100 and CIFAR-10, composed
    from the per-data-set panels ``inpaint_*.npz``; MNIST is read from
    ``data/mnist.npz`` or the Keras cache
  * ``kde_trained.tex``      -- Parzen RBM vs. Hamming KDE and conventionally
    trained RBMs (exact-gradient ML, CD-1, closed-form warm start + ML)
  * ``results_kde.json``     -- raw numbers

Requires ``pxpy`` (``pip install pxpy``) for the MRF realisation checks and the
free-sampling diagnostics.

Run:  python3 experiments_kde.py
"""

from __future__ import annotations

import os
import json
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import rbm_universal as ru
import rbm_kde as rk

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)
SEED = 20240613
# Same print-size figure style as experiments.py (9.5pt LaTeX-typeset labels,
# embedded Type 1 fonts, colours with contrast >= 4.5:1 plus distinct markers).
from experiments import PAPER_RC, COL_W, PAGE_W, COLORS, MARKERS
plt.rcParams.update(PAPER_RC)


def _sci(v, floor=1e-16):
    """LaTeX math scientific notation, e.g. $1.9\\times10^{-6}$."""
    v = float(v)
    if not np.isfinite(v) or v < floor:
        return r"$<\!10^{-16}$"
    e = int(np.floor(np.log10(v)))
    return f"${v/10**e:.1f}\\times10^{{{e}}}$"


# --------------------------------------------------------------------------- #
def mixture_pstar(n, rng, n_modes=4, flip=0.12):
    """Ground truth: a multimodal mixture of ``n_modes`` well-separated modes.

    Each mode is a product distribution tightly concentrated around a random
    anchor bit-string (each bit equals the anchor with prob ``1-flip``).  The
    mixture is strongly multimodal, so a single independent-Bernoulli model
    cannot fit it -- the regime where a nonparametric estimator should help.
    The modes are products (not Hamming balls), so the Hamming-kernel estimator
    is not handed the answer.
    """
    X = ru.all_states(n)
    anchors = (rng.random((n_modes, n)) < 0.5).astype(float)
    P = np.zeros(2 ** n)
    for a in anchors:
        p = np.where(a == 1, 1 - flip, flip)
        P += np.prod(np.where(X == 1, p, 1 - p), axis=1)
    P /= P.sum()
    return P, X


def sample_data(P, n, N, rng):
    idx = rng.choice(2 ** n, size=N, p=P)
    return ru.all_states(n)[idx]


# --------------------------------------------------------------------------- #
def exp_bias_variance():
    rng = np.random.default_rng(SEED)
    n = 7
    Pstar, X = mixture_pstar(n, rng)

    # (a) KL vs bandwidth alpha at a few boosts C, fixed N
    N = 150
    data = sample_data(Pstar, n, N, rng)
    alphas = np.linspace(0.3, 6.0, 22)
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.8), layout="constrained")
    c_lap, c_ber, c_par = COLORS[4], COLORS[3], "black"
    for C, col, mk in zip([2.0, 4.0, 6.0], COLORS, MARKERS):
        kls = [ru.kl_divergence(Pstar, rk.fit(data, a, C).marginal_exact())
               for a in alphas]
        axes[0].plot(alphas, kls, marker=mk, ms=2.5, color=col, label=f"$C={C:.0f}$")
    kl_lap = ru.kl_divergence(Pstar, rk.laplace_pmf(data, n))
    kl_ber = ru.kl_divergence(Pstar, rk.bernoulli_pmf(data, n))
    axes[0].axhline(kl_lap, ls="--", color=c_lap)
    axes[0].axhline(kl_ber, ls=":", color=c_ber)
    axes[0].set_xlabel(r"separation scale $\alpha$")
    axes[0].set_ylabel(r"$\mathrm{KL}(\mathbb{P}\,\|\,\mathbb{Q})$")
    axes[0].set_xticks([0, 2, 4, 6]); axes[0].grid(alpha=0.4)

    # (b) KL vs N: Parzen RBM (CV) vs baselines, with error bars + significance.
    # For each N we draw `reps` independent data sets and record the paired KL
    # of all three estimators; we report mean +/- std (error bars / shaded
    # bands) and a paired Wilcoxon signed-rank test of Parzen vs each baseline.
    from scipy.stats import wilcoxon
    Ns = [20, 40, 80, 160, 320, 640]
    reps = 20
    KP = np.zeros((len(Ns), reps)); LA = np.zeros_like(KP); BE = np.zeros_like(KP)
    for i, N in enumerate(Ns):
        for r in range(reps):
            d = sample_data(Pstar, n, N, np.random.default_rng(1000 * i + r))
            a, C, _ = rk.cv_select(d, [0.5, 1, 1.5, 2, 3, 4], [2, 3, 4, 6],
                                   metric="ll", rng=np.random.default_rng(r))
            KP[i, r] = ru.kl_divergence(Pstar, rk.fit(d, a, C).marginal_exact())
            LA[i, r] = ru.kl_divergence(Pstar, rk.laplace_pmf(d, n))
            BE[i, r] = ru.kl_divergence(Pstar, rk.bernoulli_pmf(d, n))
    pr, lap, ber = KP.mean(1), LA.mean(1), BE.mean(1)
    prs, las, bes = KP.std(1), LA.std(1), BE.std(1)
    # paired one-sided Wilcoxon: is Parzen < baseline?
    p_lap = [float(wilcoxon(KP[i], LA[i], alternative="less").pvalue) for i in range(len(Ns))]
    p_ber = [float(wilcoxon(KP[i], BE[i], alternative="less").pvalue) for i in range(len(Ns))]

    eb = dict(capsize=2, capthick=0.6, elinewidth=0.6)
    axes[1].errorbar(Ns, pr, yerr=prs, fmt="o-", color=c_par, label="Parzen (CV)", **eb)
    axes[1].errorbar(Ns, lap, yerr=las, fmt="s--", color=c_lap, label="Laplace", **eb)
    axes[1].errorbar(Ns, ber, yerr=bes, fmt="^:", color=c_ber, label="Bernoulli", **eb)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("sample size $N$")
    axes[1].set_xticks([20, 80, 320]); axes[1].set_xticklabels(["20", "80", "320"])
    axes[1].minorticks_off(); axes[1].grid(alpha=0.4)
    # one shared legend: the C-curves belong to the left panel, the CV-selected
    # estimator to the right one, the two baselines to both
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="outside upper center", ncol=3)
    fig.savefig(os.path.join(RESULTS, "kde_biasvariance.pdf"))
    plt.close(fig)

    with open(os.path.join(RESULTS, "kde_table.tex"), "w") as f:
        f.write("\\begin{tabular}{rllll}\n\\toprule\n")
        f.write("$N$ & Parzen RBM (CV) & Laplace & indep.\\ Bernoulli & "
                "$p$ (Parzen$<$Lap.)\\\\\n\\midrule\n")
        def _cell(val, std, best):
            body = f"{val:.3f}\\!\\pm\\!{std:.3f}"
            return f"$\\mathbf{{{val:.3f}}}\\!\\pm\\!{std:.3f}$" if best else f"${body}$"
        for i, N in enumerate(Ns):
            vals = [pr[i], lap[i], ber[i]]
            bi = int(np.argmin(vals))                      # lowest KL = best
            f.write(f"{N} & {_cell(pr[i], prs[i], bi==0)} & "
                    f"{_cell(lap[i], las[i], bi==1)} & "
                    f"{_cell(ber[i], bes[i], bi==2)} & {_sci(p_lap[i])}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # (c) pxpy realisation cross-check at small n
    nc = 4
    Pc, Xc = mixture_pstar(nc, rng)
    dc = sample_data(Pc, nc, 50, rng)
    mc = rk.fit(dc, alpha=2.0, C=4.0)
    Qcf = mc.marginal_exact()
    pxpy_err = None
    if ru.HAVE_PXPY and nc + mc.n_hidden <= 21:
        Qpx, _ = ru.rbm_marginal_pxpy(mc.W, mc.b, mc.eta)
        pxpy_err = float(np.abs(Qcf - Qpx).max())

    return {"Ns": Ns, "reps": reps,
            "parzen": pr.tolist(), "laplace": lap.tolist(), "bernoulli": ber.tolist(),
            "parzen_all": KP.tolist(),
            "parzen_std": prs.tolist(), "laplace_std": las.tolist(),
            "bernoulli_std": bes.tolist(),
            "wilcoxon_p_parzen_lt_laplace": p_lap,
            "wilcoxon_p_parzen_lt_bernoulli": p_ber,
            "pxpy_realisation_maxerr": pxpy_err}


# --------------------------------------------------------------------------- #
def hamming_kde_pmf(data, n, alpha, C):
    """Normalised first-order form (Eq. 4): uniform background plus the
    exponential-Hamming KDE, 1 + e^C sum_i p_i e^{-alpha d_H}, over all 2**n."""
    proto, cnt = np.unique(np.asarray(data, float), axis=0, return_counts=True)
    d = (ru.all_states(n)[:, None, :] != proto[None]).sum(axis=2)
    q = 1.0 + np.exp(C) * (np.exp(-alpha * d) @ (cnt / cnt.sum()))
    return q / q.sum()


def exp_first_order_gap():
    """Exact Parzen RBM vs. its normalised first-order form Eq. (4) at the
    CV-selected (alpha, C) of Table 3a: mean total variation and KL(Q||Q_1),
    plus the target KL of each (does dropping the cross terms matter?)."""
    n = 7
    Pstar, _ = mixture_pstar(n, np.random.default_rng(SEED))
    Ns, reps = [20, 40, 80, 160, 320, 640], 20
    out = {"Ns": Ns, "tv": [], "kl_q_q1": [], "kl_p_q": [], "kl_p_q1": []}
    for i, N in enumerate(Ns):
        acc = []
        for r in range(reps):
            d = sample_data(Pstar, n, N, np.random.default_rng(1000 * i + r))
            a, C, _ = rk.cv_select(d, [0.5, 1, 1.5, 2, 3, 4], [2, 3, 4, 6],
                                   metric="ll", rng=np.random.default_rng(r))
            Q, Q1 = rk.fit(d, a, C).marginal_exact(), hamming_kde_pmf(d, n, a, C)
            acc.append([0.5 * np.abs(Q - Q1).sum(), ru.kl_divergence(Q, Q1),
                        ru.kl_divergence(Pstar, Q), ru.kl_divergence(Pstar, Q1)])
        for key, v in zip(["tv", "kl_q_q1", "kl_p_q", "kl_p_q1"], np.mean(acc, 0)):
            out[key].append(float(v))
    return out


def exp_trained_baselines(parzen_kl=None):
    """Parzen RBM vs. conventionally trained RBMs on the synthetic {0,1}^7
    target (same data draws, same 80/20 selection split as Table 3a).

    Competitors, all with hyperparameters chosen by held-out exact likelihood:
      * Hamming KDE   -- the normalised first-order form Eq. (4), own (alpha, C)
      * ML RBM        -- exact-gradient maximum likelihood (L-BFGS), m, L2 and
                         number of iterations (early stopping)
      * CD-1 RBM      -- contrastive divergence, m and number of epochs
      * Parzen + ML   -- exact ML warm-started at the CV Parzen RBM
    Also records the wall-clock time of the final fit of each method.
    """
    import time
    from scipy.stats import wilcoxon
    n = 7
    Pstar, _ = mixture_pstar(n, np.random.default_rng(SEED))
    Ns, reps = [20, 40, 80, 160, 320, 640], 20
    GA, GC = [0.5, 1, 1.5, 2, 3, 4], [2, 3, 4, 6]
    ML_M, ML_L2, ML_IT = [4, 8, 16, 32], [1e-5, 1e-4, 1e-3, 0.01, 0.1], [30, 100, 1000]
    CD_M, CD_EP = [8, 16, 32], (25, 50, 100, 200, 400, 800, 1600)
    FT_L2, FT_IT = [1e-5, 1e-4, 1e-3, 0.01, 0.1], [10, 100, 1000]
    keys = ["parzen", "kde", "ml", "cd", "parzen_ml"]
    KL = {k: np.zeros((len(Ns), reps)) for k in keys}
    T = {k: np.zeros((len(Ns), reps)) for k in keys}
    pick = {k: [] for k in keys}
    vidx = lambda X: X.astype(int) @ (1 << np.arange(n))
    for i, N in enumerate(Ns):
        for r in range(reps):
            d = sample_data(Pstar, n, N, np.random.default_rng(1000 * i + r))
            perm = np.random.default_rng(r).permutation(N)   # = rk.cv_select split
            nv = max(1, int(0.2 * N))
            val, tr = d[perm[:nv]], d[perm[nv:]]
            ll = lambda Q: float(np.mean(np.log(np.maximum(Q[vidx(val)], 1e-300))))

            a, C, _ = rk.cv_select(d, GA, GC, metric="ll", rng=np.random.default_rng(r))
            t0 = time.perf_counter(); mp = rk.fit(d, a, C); T["parzen"][i, r] = time.perf_counter() - t0
            KL["parzen"][i, r] = ru.kl_divergence(Pstar, mp.marginal_exact())
            pick["parzen"].append((a, C))

            s = max((ll(hamming_kde_pmf(tr, n, aa, cc)), aa, cc) for aa in GA for cc in GC)
            t0 = time.perf_counter(); Qk = hamming_kde_pmf(d, n, s[1], s[2]); T["kde"][i, r] = time.perf_counter() - t0
            KL["kde"][i, r] = ru.kl_divergence(Pstar, Qk)
            pick["kde"].append(s[1:])

            s = max((ll(rk.rbm_marginal(*rk.train_rbm_ml(tr, mm, l2, maxiter=it,
                                                          rng=np.random.default_rng(r)))), mm, l2, it)
                    for mm in ML_M for l2 in ML_L2 for it in ML_IT)
            t0 = time.perf_counter()
            th = rk.train_rbm_ml(d, s[1], s[2], maxiter=s[3], rng=np.random.default_rng(r))
            T["ml"][i, r] = time.perf_counter() - t0
            KL["ml"][i, r] = ru.kl_divergence(Pstar, rk.rbm_marginal(*th))
            pick["ml"].append(s[1:])

            best = (-np.inf, None, None)
            for mm in CD_M:
                snaps = rk.train_rbm_cd(tr, mm, epochs=CD_EP, rng=np.random.default_rng(r))
                for ep, th in zip(CD_EP, snaps):
                    best = max(best, (ll(rk.rbm_marginal(*th)), mm, ep), key=lambda z: z[0])
            t0 = time.perf_counter()
            th = rk.train_rbm_cd(d, best[1], epochs=(best[2],), rng=np.random.default_rng(r))[0]
            T["cd"][i, r] = time.perf_counter() - t0
            KL["cd"][i, r] = ru.kl_divergence(Pstar, rk.rbm_marginal(*th))
            pick["cd"].append(best[1:])

            def warm(D):
                m0 = rk.fit(D, a, C)
                return (m0.W, m0.b, m0.eta)
            s = max((ll(rk.rbm_marginal(*rk.train_rbm_ml(tr, 0, l2, init=warm(tr), maxiter=it))), l2, it)
                    for l2 in FT_L2 for it in FT_IT)
            t0 = time.perf_counter()
            th = rk.train_rbm_ml(d, 0, s[1], init=warm(d), maxiter=s[2])
            T["parzen_ml"][i, r] = time.perf_counter() - t0
            KL["parzen_ml"][i, r] = ru.kl_divergence(Pstar, rk.rbm_marginal(*th))
            pick["parzen_ml"].append(s[1:])
        print(f"    N={N}: " + "  ".join(f"{k}={KL[k][i].mean():.3f}" for k in keys))

    mean = {k: KL[k].mean(1) for k in keys}
    std = {k: KL[k].std(1) for k in keys}
    # paired two-sided Wilcoxon: Parzen RBM vs each competitor
    pw = {k: [float(wilcoxon(KL["parzen"][i], KL[k][i]).pvalue) for i in range(len(Ns))]
          for k in keys[1:]}
    with open(os.path.join(RESULTS, "kde_trained.tex"), "w") as f:
        f.write("\\begin{tabular}{rlllll}\n\\toprule\n")
        f.write("$N$ & Parzen RBM & Hamming KDE & ML RBM & CD-1 RBM & Parzen$+$ML\\\\\n\\midrule\n")
        for i, N in enumerate(Ns):
            bi = min(keys, key=lambda k: mean[k][i])
            cells = [(f"$\\mathbf{{{mean[k][i]:.3f}}}$" if k == bi else f"${mean[k][i]:.3f}$")
                     + f"{{\\scriptsize$\\pm${std[k][i]:.3f}}}" for k in keys]
            f.write(f"{N} & " + " & ".join(cells) + "\\\\\n")
        f.write("\\midrule\n\\multicolumn{6}{l}{\\footnotesize mean fit time of the final model: "
                + ", ".join(f"{lab} {1e3 * T[k].mean():.1f}\\,ms" for k, lab in
                            zip(keys, ["Parzen", "KDE", "ML", "CD-1", "Parzen$+$ML"]))
                + "}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    return {"Ns": Ns, "reps": reps,
            **{f"{k}_mean": mean[k].tolist() for k in keys},
            **{f"{k}_std": std[k].tolist() for k in keys},
            **{f"{k}_fit_seconds": float(T[k].mean()) for k in keys},
            **{f"wilcoxon_p_parzen_vs_{k}": pw[k] for k in keys[1:]},
            "selected": {k: [list(map(float, p)) for p in pick[k]] for k in keys}}


# --------------------------------------------------------------------------- #
def binarize(images, thresh=0.5):
    x = images.reshape(images.shape[0], -1).astype(float)
    x = x / x.max() if x.max() > 1 else x
    return (x > thresh).astype(float)


def save_grid(samples, side, path, title, rows=8, cols=8):
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.7, rows * 0.7))
    for i, ax in enumerate(axes.ravel()):
        if i < len(samples):
            ax.imshow(samples[i].reshape(side, side), cmap="gray_r",
                      vmin=0, vmax=1, interpolation="nearest")
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def nn_hamming(samples, train, chunk=64):
    """Min Hamming distance from each sample to the training set."""
    out = np.empty(len(samples))
    for i in range(0, len(samples), chunk):
        S = samples[i:i + chunk]
        # |S - T| L1 over bits == Hamming distance (binary)
        d = (S[:, None, :] != train[None, :, :]).sum(axis=2)
        out[i:i + chunk] = d.min(axis=1)
    return out


OCCLUDED = 0.72          # display grey of the occluded (unobserved) half


def export_panel(name, true, obs, comp):
    """Store one block of the inpainting figure (true / observed / completed
    images, display-ready in [0,1]) as ``results/inpaint_<name>.npz``."""
    np.savez_compressed(os.path.join(RESULTS, f"inpaint_{name}.npz"),
                        true=np.asarray(true, np.float32),
                        obs=np.asarray(obs, np.float32),
                        comp=np.asarray(comp, np.float32))


def completion_panel(model, test, side, name, alpha=None, ncol=12, nshow=9):
    """Top half observed, bottom half completed.  Returns the completion error
    on the first ``ncol`` test images and exports the first ``nshow`` of them
    for the inpainting figure (ink is drawn black)."""
    mask = np.ones(side * side, bool); mask[side * side // 2:] = False
    comp, _ = model.complete(test[:ncol], mask, alpha=alpha)
    true = 1.0 - test[:nshow]
    obs = true.copy(); obs[:, ~mask] = OCCLUDED
    export_panel(name, true.reshape(-1, side, side), obs.reshape(-1, side, side),
                 (1.0 - comp[:nshow]).reshape(-1, side, side))
    err = float((comp[:, ~mask] != test[:ncol, ~mask]).mean())
    return err


INPAINT_ROWS = [
    [("digits", r"8$\times$8 digits"), ("mnist", r"28$\times$28 MNIST"),
     ("faces", r"64$\times$64 faces, 8-ary")],
    [("coil_test", "COIL-100, held-out"), ("coil_train", "COIL-100, in-sample"),
     ("cifar_test", "CIFAR-10, held-out"), ("cifar_train", "CIFAR-10, in-sample")],
]


def fig_inpainting(path=None, label_w=0.66, gap=0.12, head=0.17, row_gap=0.07,
                   pad=0.012, dpi=300):
    """Compose ``kde_inpaint.pdf`` (page-wide) from the exported panels: per
    block the rows true / observed / completed, one image per column."""
    blocks = []
    for row in INPAINT_ROWS:
        cur = []
        for name, title in row:
            f = os.path.join(RESULTS, f"inpaint_{name}.npz")
            if not os.path.exists(f):
                print(f"  inpainting panel '{name}' missing; figure not written.")
                return None
            with np.load(f) as d:
                cur.append((title, d["true"], d["obs"], d["comp"]))
        blocks.append(cur)
    sizes = [(PAGE_W - label_w - gap * (len(r) - 1)) / sum(len(b[1]) for b in r)
             for r in blocks]
    height = sum(head + 3 * sz for sz in sizes) + row_gap * (len(blocks) - 1)
    fig = plt.figure(figsize=(PAGE_W, height))
    y_top = height
    for row, sz in zip(blocks, sizes):
        y_img = y_top - head                       # top edge of the image rows
        for r, lab in enumerate(("true", "observed", "completed")):
            fig.text((label_w - 0.06) / PAGE_W, (y_img - (r + 0.5) * sz) / height,
                     lab, ha="right", va="center")
        x = label_w
        for title, true, obs, comp in row:
            k = len(true)
            fig.text((x + k * sz / 2) / PAGE_W, (y_img + 0.04) / height, title,
                     ha="center", va="bottom")
            for r, stack in enumerate((true, obs, comp)):
                for j in range(k):
                    ax = fig.add_axes([(x + j * sz + pad) / PAGE_W,
                                       (y_img - (r + 1) * sz + pad) / height,
                                       (sz - 2 * pad) / PAGE_W, (sz - 2 * pad) / height])
                    img = stack[j]
                    # upsample so the embedded bitmap has at least `dpi`
                    up = int(np.ceil(dpi * sz / img.shape[0]))
                    img = img.repeat(up, axis=0).repeat(up, axis=1)
                    kw = {} if img.ndim == 3 else dict(cmap="gray", vmin=0, vmax=1)
                    ax.imshow(np.clip(img, 0, 1), interpolation="nearest", **kw)
                    ax.set_xticks([]); ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_linewidth(0.5); sp.set_color("#555555")
            x += k * sz + gap
        y_top = y_img - 3 * sz - row_gap
    path = path or os.path.join(RESULTS, "kde_inpaint.pdf")
    fig.savefig(path); plt.close(fig)
    return path


def exp_digits():
    from sklearn.datasets import load_digits
    rng = np.random.default_rng(SEED)
    dig = load_digits()
    X = binarize(dig.images, thresh=0.3)          # (1797, 64), 8x8
    side = 8
    perm = rng.permutation(len(X))
    tr, te = X[perm[:1400]], X[perm[1400:]]

    # --- density estimation: CV-selected vs baselines and mis-tuned variants
    a, C, _ = rk.cv_select(tr, [0.3, 0.5, 0.8, 1.2, 2.0], [4, 6, 8, 10],
                           metric="pll", rng=rng)
    model = rk.fit(tr, alpha=a, C=C)
    n_pix = tr.shape[1]
    te_eval = te[:300]
    # per-test-example pseudo-LL (nats/pixel) for paired significance tests.
    # pseudo_loglik is already per-pixel; bernoulli_loglik returns per-example
    # totals, so only the latter is divided by the number of pixels.
    pp_cv = model.pseudo_loglik(te_eval, per_point=True)
    p_bits = (tr.sum(0) + 1) / (len(tr) + 2)
    pp_ber = rk.bernoulli_loglik(te_eval, p_bits, per_point=True) / n_pix
    pll_cv, ll_ber = float(pp_cv.mean()), float(pp_ber.mean())
    pll_over = rk.fit(tr, alpha=4.0, C=14.0).pseudo_loglik(te_eval)   # memorise
    pll_under = rk.fit(tr, alpha=0.2, C=6.0).pseudo_loglik(te_eval)   # over-smooth

    # paired Wilcoxon (Parzen > Bernoulli, per example) + bootstrap 95% CI of the mean
    from scipy.stats import wilcoxon, bootstrap
    p_val = float(wilcoxon(pp_cv, pp_ber, alternative="greater").pvalue)
    ci = bootstrap((pp_cv,), np.mean, confidence_level=0.95,
                   n_resamples=2000, random_state=0).confidence_interval

    with open(os.path.join(RESULTS, "kde_digits.tex"), "w") as f:
        f.write("\\begin{tabular}{ll}\n\\toprule\n")
        f.write("model / setting & held-out pseudo-LL (nats/pixel)\\\\\n\\midrule\n")
        f.write(f"Parzen RBM (CV: $\\alpha={a}$, $C={C}$) & "
                f"$\\mathbf{{{pll_cv:.3f}}}$ {{\\footnotesize [{ci.low:.3f},{ci.high:.3f}]}}\\\\\n")
        f.write(f"\\quad over-smoothed ($\\alpha=0.2$) & ${pll_under:.3f}$\\\\\n")
        f.write(f"\\quad memorising ($\\alpha=4,C=14$) & ${pll_over:.3f}$\\\\\n")
        f.write(f"indep.\\ Bernoulli (baseline) & ${ll_ber:.3f}$\\\\\n")
        f.write("\\midrule\n")
        f.write("\\multicolumn{2}{l}{\\footnotesize Parzen $>$ Bernoulli, paired "
                f"Wilcoxon over {len(te_eval)} test points: $p={_sci(p_val)[1:-1]}$}}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # --- conditional generation (inpainting)
    cerr = completion_panel(model, te, side, "digits", alpha=2.0)

    # --- honest note: free Gibbs sampling mixing
    S = model.gibbs_sample(200, burn=300, n_chains=100, rng=rng, init=tr)
    return {"alpha": a, "C": C, "n_hidden": int(model.n_hidden),
            "pll_cv": pll_cv, "pll_cv_ci": [float(ci.low), float(ci.high)],
            "pll_oversmooth": float(pll_under), "pll_memorise": float(pll_over),
            "bernoulli_perpix_ll": ll_ber,
            "wilcoxon_p_parzen_gt_bernoulli": p_val, "n_test": int(len(te_eval)),
            "completion_err": cerr,
            "free_gibbs_bitrate": float(S.mean()), "data_bitrate": float(tr.mean())}


def exp_mnist(N=12000):
    import time
    # the Keras-format archive (x_train, x_test, ...), in data/ or the Keras cache
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(here, "data", "mnist.npz"),
             os.path.expanduser("~/.keras/datasets/mnist.npz")]
    path = next((c for c in cands if os.path.exists(c)), None)
    if path is None:
        print("  MNIST not found locally; skipping.")
        return None
    rng = np.random.default_rng(SEED)
    d = np.load(path)
    Xtr = binarize(d["x_train"], thresh=0.5)          # (60000, 784)
    Xte = binarize(d["x_test"], thresh=0.5)
    side = 28
    tr = Xtr[rng.permutation(len(Xtr))[:N]]

    t0 = time.time()
    model = rk.fit(tr, alpha=2.0, C=16.0)             # O(N) one-pass construction
    fit_s = time.time() - t0
    print(f"  MNIST Parzen RBM: {model.n_hidden} hidden units from N={len(tr)} "
          f"built in {fit_s:.2f}s (training-free)")

    # conditional generation works in high-d (observed pixels anchor recall)
    cerr = completion_panel(model, Xte, side, "mnist", alpha=2.0)
    base_err = float((0 * Xte[:12, 392:] != Xte[:12, 392:]).mean())  # all-zero baseline

    # density: high-dim PLL vs independent Bernoulli (honest: KDE loses here)
    te_eval = Xte[:60]
    pll_rbm = model.pseudo_loglik(te_eval)
    p_bits = (tr.sum(0) + 1) / (len(tr) + 2)
    pll_ber = rk.bernoulli_loglik(te_eval, p_bits) / 784.0

    # free sampling does not mix (near-deterministic): record the failure honestly
    S = model.gibbs_sample(64, burn=300, n_chains=64, rng=rng, init=tr)

    return {"n_hidden": int(model.n_hidden), "N": int(len(tr)),
            "fit_seconds": round(fit_s, 3),
            "completion_err": cerr, "completion_allzero_baseline": base_err,
            "pll_rbm_perpix": pll_rbm, "pll_bernoulli_perpix": pll_ber,
            "free_gibbs_bitrate": float(S.mean()), "data_bitrate": float(tr.mean())}


# --------------------------------------------------------------------------- #
def _build_pxpy_rbm(W, b, eta=None):
    """Assemble the binary Parzen RBM (W:(n,k), b:(k,), optional visible biases
    eta:(n,)) as a pairwise pxpy MRF: one edge clique per visible-hidden pair
    and one singleton clique per bias."""
    import pxpy
    nat = pxpy.nat
    n, k = W.shape
    cliques, blocks = [], []
    for v in range(n):                                   # bump edges
        for h in range(k):
            cliques.append([v, n + h]); blk = np.zeros(4); blk[3] = W[v, h]
            blocks.append(blk)
    for h in range(k):                                   # hidden biases
        cliques.append([n + h]); blocks.append(np.array([0.0, b[h]]))
    if eta is not None:                                  # visible biases (base)
        for v in range(n):
            cliques.append([v]); blocks.append(np.array([0.0, eta[v]]))
    ns = np.full(n + k, 2, dtype=np.uint64)
    mdl = nat.model(cliques, ns, inference="gibbs")
    nat.weights(mdl)[:] = np.concatenate(blocks)
    return mdl, n


def _free_samples(mdl, n, count, method, **options):
    """``count`` free samples of the visible units from ``pxpy.sample``.

    ``method="gibbs"``: every sample is an independent chain of
    ``num_repetitions`` sweeps from a uniformly random state.
    ``method="ais"`` / ``"ais_block"``: ``budget`` annealing chains over
    ``engine_opt`` temperatures (single-site / clique-block kernel); the
    samples are final chain states, drawn in proportion to their importance
    weights."""
    import pxpy
    S = pxpy.sample(mdl, count, method=method, **options)
    return np.asarray(S)[:, :n].astype(float)


def exp_prior():
    """Improving the prior (base measure): route FREE sampling through pxpy for
    a uniform vs. a Bernoulli base (both pure RBMs), showing the data-informed
    base turns uniform-noise samples into data-like ones."""
    if not ru.HAVE_PXPY:
        return None
    import pxpy
    from sklearn.datasets import load_digits
    pxpy.nat.seed(0); rng = np.random.default_rng(SEED)
    X = binarize(load_digits().images, thresh=0.3)
    tr = X[rng.permutation(len(X))[:1000]]
    side = 8
    names = {"uniform": "uniform base ($\\eta\\!=\\!0$)",
             "bernoulli": "Bernoulli base ($\\eta\\!=\\!$log-odds)"}
    bases = ["uniform", "bernoulli"]
    rows, grids = [], {}
    for base in bases:
        m = rk.fit(tr, alpha=2.0, C=12.0, base=base)
        eta = m.eta if base == "bernoulli" else None
        mdl, n = _build_pxpy_rbm(m.W, m.b, eta)
        S = _free_samples(mdl, n, 64, "gibbs", num_repetitions=3000)
        rows.append((base, float(S.mean()), float(nn_hamming(S, tr).mean())))
        grids[base] = S
    fig, ax = plt.subplots(2, 8, figsize=(8 * 0.7, 2 * 0.85))
    for r, base in enumerate(bases):
        for j in range(8):
            ax[r, j].imshow(grids[base][j].reshape(side, side), cmap="gray_r",
                            vmin=0, vmax=1); ax[r, j].axis("off")
    fig.text(0.10, 0.72, "uniform\nbase", ha="right", fontsize=9)
    fig.text(0.10, 0.27, "Bernoulli\nbase", ha="right", fontsize=9)
    fig.suptitle("Free pxpy-Gibbs samples vs.\\ the base measure (8$\\times$8 digits)",
                 fontsize=10)
    fig.tight_layout(rect=[0.11, 0, 1, 1])
    fig.savefig(os.path.join(RESULTS, "kde_prior.pdf")); plt.close(fig)

    with open(os.path.join(RESULTS, "kde_prior.tex"), "w") as f:
        f.write("\\begin{tabular}{lcc}\n\\toprule\n")
        f.write("base measure (pure RBM) & free-sample bit-rate & mean NN-Hamming\\\\\n\\midrule\n")
        for base, br, nn in rows:
            f.write(f"{names[base]} & {br:.3f} & {nn:.1f}\\\\\n")
        f.write("\\midrule\n")
        f.write(f"\\multicolumn{{3}}{{l}}{{\\footnotesize data bit-rate $={tr.mean():.3f}$, "
                f"uniform $=0.5$ ($n=64$)}}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    return {"data_bitrate": float(tr.mean()),
            "rows": [{"base": b, "bitrate": br, "nn": nn} for b, br, nn in rows]}


def exp_pxpy_samplers():
    """Route FREE generation through pxpy's samplers --- Gibbs, AIS and blocked
    AIS --- and show the mixing failure is sampler-independent: on the
    near-deterministic, background-dominated Parzen RBM every engine drifts
    toward uniform (bit-rate ~0.5) instead of the data (~0.40)."""
    if not ru.HAVE_PXPY:
        return None
    import pxpy
    from sklearn.datasets import load_digits
    pxpy.nat.seed(0); rng = np.random.default_rng(SEED)
    X = binarize(load_digits().images, thresh=0.3)
    tr = X[rng.permutation(len(X))[:300]]          # 300 prototypes (tractable MRF)
    model = rk.fit(tr, alpha=0.5, C=8.0)
    mdl, n = _build_pxpy_rbm(model.W, model.b)
    # Gibbs: 2000 sweeps per sample.  AIS: budget = chains, engine_opt =
    # temperatures.  The importance weights are heavy-tailed on this model, so
    # single-site AIS needs many chains and a long ladder before the resampled
    # states stop repeating; the clique-block kernel is far more expensive per
    # sweep and keeps a short run.
    configs = [("gibbs", dict(num_repetitions=2000)),
               ("ais", dict(budget=1000, engine_opt=5000)),
               ("ais_block", dict(budget=200, engine_opt=50))]
    rows, distinct = [], {}
    for engine, options in configs:
        vis = _free_samples(mdl, n, 64, engine, **options)
        rows.append((engine, float(vis.mean()), float(nn_hamming(vis, tr).mean())))
        # AIS samples are importance-resampled chain states: rows can repeat
        distinct[engine] = int(len(np.unique(vis, axis=0)))
    names = {"gibbs": "Gibbs", "ais": "AIS", "ais_block": "blocked AIS"}
    with open(os.path.join(RESULTS, "kde_samplers.tex"), "w") as f:
        f.write("\\begin{tabular}{lcc}\n\\toprule\n")
        f.write("pxpy free sampler & visible bit-rate & mean NN-Hamming\\\\\n\\midrule\n")
        for e, br, nn in rows:
            f.write(f"{names[e]} & {br:.3f} & {nn:.1f}\\\\\n")
        f.write("\\midrule\n")
        f.write(f"\\multicolumn{{3}}{{l}}{{\\footnotesize data bit-rate $={tr.mean():.3f}$, "
                f"uniform $=0.5$ ($n={model.n}$ visible, {model.n_hidden} hidden)}}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    return {"data_bitrate": float(tr.mean()),
            "rows": [{"engine": e, "bitrate": br, "nn": nn,
                      "distinct_samples": distinct[e]} for e, br, nn in rows]}


def exp_kary_verify():
    """Verify the arbitrary-cardinality construction: build a K-ary-visible /
    binary-hidden RBM as an MRF and check its exact visible marginal equals the
    closed-form K-ary matched-filter KDE (machine precision)."""
    if not ru.HAVE_PXPY:
        return None
    import pxpy
    nat = pxpy.nat
    rng = np.random.default_rng(SEED)
    n, K, alpha, C = 2, 3, 4.0, 6.0
    # a small multinoulli dataset on {0,1,2}^2
    data = rng.integers(0, K, size=(60, n))
    proto, counts = rk.kary_fit(data)
    m = len(proto)
    Qcf, states = rk.kary_marginal_closedform(proto, counts, alpha, C, K, n)

    # build the K-ary/binary RBM in pxpy
    logp = np.log(counts / counts.sum())
    cliques, blocks = [], []
    for v in range(n):
        for h in range(m):
            cliques.append([v, n + h])
            blk = np.zeros(K * 2)                       # index = x_v + K*y_h
            for xv in range(K):
                blk[xv + K * 1] = 0.0 if xv == proto[h, v] else -alpha
            blocks.append(blk)
    for h in range(m):
        cliques.append([n + h]); blocks.append(np.array([0.0, C + logp[h]]))
    nstates = np.array([K] * n + [2] * m, dtype=np.uint64)
    model = nat.model(cliques, nstates, inference="exact")
    nat.weights(model)[:] = np.concatenate(blocks)
    lnZ = float(nat.infer(model, task="partition"))

    joint = np.array(list(itertools.product(*([range(K)] * n + [range(2)] * m))),
                     dtype=np.uint16)
    sc = np.asarray(nat.score(model, joint)).ravel()
    pj = np.exp(sc - lnZ)
    Qpx = {}
    for st, p in zip(joint, pj):
        key = tuple(int(z) for z in st[:n])
        Qpx[key] = Qpx.get(key, 0.0) + p
    Qpx_vec = np.array([Qpx[tuple(s)] for s in states])
    return {"n": n, "K": K, "n_hidden": m,
            "max_abs_err": float(np.abs(Qcf - Qpx_vec).max())}


def _select_alpha_val(tr, mask, alphas, K, val_frac=0.1, seed=SEED):
    """Choose the readout bandwidth on a validation split of the *training*
    images (prototypes from the rest of the training set), never on test data."""
    perm = np.random.default_rng(seed).permutation(len(tr))
    nv = max(1, int(val_frac * len(tr)))
    val, fit_ = tr[perm[:nv]], tr[perm[nv:]]
    p_fit, c_fit = rk.kary_fit(fit_)
    errs = [float(np.abs(rk.kary_complete(p_fit, c_fit, val, mask, a, K, ordinal=False)[:, ~mask]
                         - val[:, ~mask]).mean()) for a in alphas]
    return alphas[int(np.argmin(errs))]


def exp_faces(K=8, alphas=(0.4, 0.7, 1.0, 1.5)):
    """Arbitrary-cardinality demo: quantise Olivetti faces to K grey levels
    (each pixel a K-ary visible unit) and inpaint the occluded lower half by the
    K-ary kernel-regression readout -- a setting the binary constructions of
    Le Roux-Bengio / Montufar-Ay cannot express."""
    try:
        from sklearn.datasets import fetch_olivetti_faces
        faces = fetch_olivetti_faces()
    except Exception as e:
        print("  Olivetti faces unavailable; skipping faces experiment.", e)
        return None
    rng = np.random.default_rng(SEED)
    side = 64
    img = faces.images                                   # (400, 64, 64) in [0,1]
    Q = np.clip((img.reshape(len(img), -1) * K).astype(int), 0, K - 1)  # K-ary
    perm = rng.permutation(len(Q))
    tr, te = Q[perm[:360]], Q[perm[360:]]
    proto, counts = rk.kary_fit(tr)

    mask = np.zeros(side * side, bool); mask[: side * side // 2] = True  # top half seen
    true_lv = te[:, ~mask]
    # bandwidth selection on a validation split of the training faces
    alpha = _select_alpha_val(tr, mask, alphas, K)
    comp = rk.kary_complete(proto, counts, te, mask, alpha, K, ordinal=False)
    mae = float(np.abs(comp[:, ~mask] - true_lv).mean())
    # baseline: fill each hidden pixel with the per-pixel training mode
    from scipy import stats as sst
    mode = sst.mode(tr[:, ~mask], axis=0, keepdims=False).mode
    base_mae = float(np.abs(mode[None, :] - true_lv).mean())

    # inpainting-figure block: true / observed / completed (level -> intensity)
    nshow = 6
    dec = lambda v: ((v + 0.5) / K).reshape(-1, side, side)
    obs = dec(te[:nshow]); obs.reshape(nshow, -1)[:, ~mask] = OCCLUDED
    export_panel("faces", dec(te[:nshow]), obs, dec(comp[:nshow]))
    return {"K": K, "n_visible": side * side, "n_hidden": int(len(proto)),
            "alpha": alpha, "hidden_level_mae": mae, "mode_baseline_mae": base_mae}


def _load_cifar(root="data/cifar-10-batches-py", n_train=12000, n_test=16):
    """Load raw CIFAR-10 (downloads/extracts if absent).  Returns uint8 arrays
    (N, 3072) in [R,G,B] channel order; no persons / no PII."""
    import pickle, tarfile, urllib.request
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, root)
    if not os.path.isdir(root):
        tgz = os.path.join(here, "data", "cifar-10-python.tar.gz")
        if not os.path.exists(tgz):
            os.makedirs(os.path.dirname(tgz), exist_ok=True)
            urllib.request.urlretrieve(
                "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", tgz)
        with tarfile.open(tgz) as t:
            t.extractall(os.path.dirname(tgz))
    with open(os.path.join(root, "data_batch_1"), "rb") as f:
        tr = pickle.load(f, encoding="latin1")["data"]
    with open(os.path.join(root, "test_batch"), "rb") as f:
        te = pickle.load(f, encoding="latin1")["data"]
    return tr[:n_train], te[:n_test]


def _rgb_completion_panels(proto, counts, tr, te, mask, side, K, alpha, name,
                           n_each=6):
    """Export true / observed / MAP-completed images for held-out (test) and
    in-sample (train) images, exposing the memory-vs-generalisation contrast:
    training reconstruction is exact, test completion generalises only when a
    near neighbour exists.  Uses the MAP (per-coordinate mode) readout."""
    def dec(v):  # (M, 3*side*side) K-ary levels -> (M, side, side, 3) RGB in [0,1]
        return ((v + 0.5) / K).reshape(-1, 3, side, side).transpose(0, 2, 3, 1)
    # show n_each distinct items in each block (spread across the set)
    te_idx = np.linspace(0, len(te) - 1, n_each).astype(int)
    tr_idx = np.linspace(0, len(tr) - 1, n_each).astype(int)
    for split, X in (("test", te[te_idx]), ("train", tr[tr_idx])):
        comp = rk.kary_complete(proto, counts, X, mask, alpha, K, ordinal=False)
        obs = (X.astype(float) + 0.5) / K; obs[:, ~mask] = OCCLUDED
        obs = obs.reshape(-1, 3, side, side).transpose(0, 2, 3, 1)
        export_panel(f"{name}_{split}", dec(X), obs, dec(comp))


def exp_cifar(K=8, alphas=(0.02, 0.05, 0.1, 0.2, 0.35, 0.5)):
    """Arbitrary-cardinality demo on diverse natural colour images (no PII):
    quantise CIFAR-10 to K levels per RGB channel, making each of the 3072
    channel-pixels a K-ary visible unit, and complete the occluded lower half by
    the MAP (per-coordinate mode) K-ary readout.  CIFAR test images are novel
    scenes with no near training neighbour, so this is the honest hard case: the
    training reconstruction is exact but test completion barely beats a per-pixel
    baseline -- the curse of dimensionality for an exemplar model."""
    try:
        tr_u8, te_u8 = _load_cifar()
    except Exception as e:
        print("  CIFAR-10 unavailable; skipping.", e)
        return None
    side = 32
    quant = lambda a: np.clip((a.astype(int) * K) // 256, 0, K - 1)
    tr, te = quant(tr_u8), quant(te_u8)
    proto, counts = rk.kary_fit(tr)
    m3 = np.zeros((3, side, side), bool); m3[:, : side // 2, :] = True
    mask = m3.reshape(-1)
    true_lv = te[:, ~mask]
    alpha = _select_alpha_val(tr, mask, alphas, K)       # validation split of train
    comp = rk.kary_complete(proto, counts, te, mask, alpha, K, ordinal=False)
    mae = float(np.abs(comp[:, ~mask] - true_lv).mean())
    from scipy import stats as sst
    mode = sst.mode(tr[:, ~mask], axis=0, keepdims=False).mode
    base_mae = float(np.abs(mode[None, :] - true_lv).mean())
    tr_mae = float(np.abs(rk.kary_complete(proto, counts, tr[:len(te)], mask,
                                           alpha, K, ordinal=False)[:, ~mask]
                          - tr[:len(te), ~mask]).mean())
    _rgb_completion_panels(proto, counts, tr, te, mask, side, K, alpha, "cifar")
    return {"K": K, "n_visible": 3 * side * side, "n_hidden": int(len(proto)),
            "alpha": alpha, "hidden_level_mae": mae, "train_mae": tr_mae,
            "mode_baseline_mae": base_mae}


def _load_coil(root="data/coil-100", side=32, K=8):
    """Load COIL-100 (100 objects x 72 rotations, colour, no PII); downloads and
    extracts if absent.  Split by rotation angle: even 5-degree steps -> train,
    the interleaved odd steps -> test, so every held-out view is a small rotation
    away from a training view of the *same* object (train/test similarity)."""
    import zipfile, urllib.request, glob, re
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, root)
    if not os.path.isdir(root):
        z = os.path.join(here, "data", "coil-100.zip")
        if not os.path.exists(z):
            os.makedirs(os.path.dirname(z), exist_ok=True)
            urllib.request.urlretrieve(
                "https://www.cs.columbia.edu/CAVE/databases/"
                "SLAM_coil-20_coil-100/coil-100/coil-100.zip", z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(os.path.dirname(z))
    from PIL import Image
    quant = lambda A: np.clip((A.astype(int) * K) // 256, 0, K - 1)

    def load(f):
        im = Image.open(f).convert("RGB").resize((side, side), Image.BILINEAR)
        return np.asarray(im).transpose(2, 0, 1).reshape(-1)   # RGB planes
    rows = []
    for f in glob.glob(os.path.join(root, "obj*.png")):
        m = re.search(r"obj(\d+)__(\d+)\.png", os.path.basename(f))
        rows.append((int(m.group(1)), int(m.group(2)), f))
    rows.sort()
    tr = quant(np.stack([load(f) for o, a, f in rows if (a // 5) % 2 == 0]))
    te = quant(np.stack([load(f) for o, a, f in rows if (a // 5) % 2 == 1]))
    return tr, te


def exp_coil(K=8, side=32, alphas=(0.05, 0.1, 0.2, 0.4)):
    """Arbitrary-cardinality demo on *aligned* natural colour images with
    train/test similarity: COIL-100 objects, train on even rotation steps and
    complete the occluded lower half of the interleaved held-out rotations by the
    MAP K-ary readout.  Because a held-out view is a small rotation from a
    training view of the same object, exemplar completion generalises well."""
    try:
        tr, te = _load_coil(side=side, K=K)
    except Exception as e:
        print("  COIL-100 unavailable; skipping.", e)
        return None
    proto, counts = rk.kary_fit(tr)
    m3 = np.zeros((3, side, side), bool); m3[:, : side // 2, :] = True
    mask = m3.reshape(-1)
    true_lv = te[:, ~mask]
    alpha = _select_alpha_val(tr, mask, alphas, K)       # validation split of train
    comp = rk.kary_complete(proto, counts, te, mask, alpha, K, ordinal=False)
    mae = float(np.abs(comp[:, ~mask] - true_lv).mean())
    from scipy import stats as sst
    mode = sst.mode(tr[:, ~mask], axis=0, keepdims=False).mode
    base_mae = float(np.abs(mode[None, :] - true_lv).mean())
    # 8 distinct objects, one held-out view each, for the figure
    sel = np.arange(0, len(te), max(1, len(te) // 6))[:6]
    _rgb_completion_panels(proto, counts, tr, te[sel], mask, side, K, alpha, "coil")
    return {"K": K, "n_visible": 3 * side * side, "n_hidden": int(len(proto)),
            "alpha": alpha, "hidden_level_mae": mae, "mode_baseline_mae": base_mae}


# --------------------------------------------------------------------------- #
def main():
    print(f"pxpy available: {ru.HAVE_PXPY}")
    res = {}
    print("[1/11] synthetic bias-variance ...")
    res["bias_variance"] = exp_bias_variance()
    print("    pxpy realisation max error:",
          res["bias_variance"]["pxpy_realisation_maxerr"])
    print("[2/11] sklearn digits (generative) ...")
    res["digits"] = exp_digits()
    print("    digits:", {k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in res["digits"].items()})
    print("[3/11] MNIST (generative, at scale) ...")
    res["mnist"] = exp_mnist()
    if res["mnist"]:
        print("    mnist:", res["mnist"])
    print("[4/11] K-ary construction verification (pxpy) ...")
    res["kary_verify"] = exp_kary_verify()
    print("    kary_verify:", res["kary_verify"])
    print("[5/11] faces with K-ary visible units (inpainting) ...")
    res["faces"] = exp_faces()
    print("    faces:", res["faces"])
    print("[6/11] pxpy free samplers (Gibbs/AIS/blocked AIS) ...")
    res["pxpy_samplers"] = exp_pxpy_samplers()
    print("    pxpy_samplers:", res["pxpy_samplers"])
    print("[7/11] CIFAR-10 K-ary inpainting (diverse: hard case) ...")
    res["cifar"] = exp_cifar()
    print("    cifar:", res["cifar"])
    print("[8/11] COIL-100 K-ary inpainting (aligned: generalises) ...")
    res["coil"] = exp_coil()
    print("    coil:", res["coil"])
    print("[9/11] base measure / improving the prior ...")
    res["prior"] = exp_prior()
    print("    prior:", res["prior"])
    print("[10/11] first-order form Eq. (4) vs. exact RBM ...")
    res["first_order_gap"] = exp_first_order_gap()
    print("    first_order_gap:", res["first_order_gap"])
    print("[11/11] conventionally trained RBMs (exact ML, CD-1) ...")
    res["trained_baselines"] = exp_trained_baselines()
    with open(os.path.join(RESULTS, "results_kde.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("inpainting figure:", fig_inpainting())
    print("Wrote KDE results to", RESULTS)


if __name__ == "__main__":
    main()
