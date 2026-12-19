"""
experiments.py
==============

Empirical verification of the constructive universal-approximation theorem for
RBMs with ``m = 2**n`` hidden units (see the paper).

Produces, in ``results/``:

  * ``conv.pdf``       -- KL / TV vs. the boost scale C (coupled alpha), several n
  * ``two_scale.pdf``  -- why a single scale is not enough: boosting only alpha
                          plateaus at a non-zero floor; the boost C removes it
  * ``fit.pdf``        -- a structured n=3 target P vs. the RBM marginal Q
  * ``pxpy_check.tex`` -- table: pxpy exact inference vs. closed form
  * ``conv_table.tex`` -- table of KL/TV vs C
  * ``results.json``   -- all numbers, for the record

Requires ``pxpy`` (``pip install pxpy``) for the exact-inference checks.

Run:  python3 experiments.py
"""

from __future__ import annotations

import os
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import rbm_universal as ru

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)

SEED = 20240613
# Figures are drawn at their printed size (AAAI column: 3.3125in, page: 7in)
# with 9.5pt labels, so they are included unscaled and every label stays above
# the 9pt minimum of the AAAI author kit.  Colours have a contrast ratio of at
# least 4.5:1 on white and every series also differs by marker / line style.
COL_W, PAGE_W = 3.31, 7.0
COLORS = ["#0b5fa5", "#b34100", "#1b7837", "#762a83", "#555555"]
MARKERS = ["o", "s", "^", "D", "v"]
PAPER_RC = {
    "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "axes.linewidth": 0.6, "grid.linewidth": 0.5, "lines.linewidth": 1.0,
    "lines.markersize": 3.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.0,
    "legend.frameon": False, "legend.handlelength": 1.6,
    "legend.columnspacing": 1.0, "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2, "legend.borderpad": 0.2,
    "figure.dpi": 120, "savefig.dpi": 600,
    # AAAI forbids Type 3 fonts; 42 embeds TrueType instead.
    "pdf.fonttype": 42, "ps.fonttype": 42,
}
if shutil.which("latex"):
    # Labels typeset by LaTeX in the paper's own fonts: embedded Type 1, no
    # CID / Identity-H fonts (which AAAI Press does not accept in figures).
    PAPER_RC.update({
        "text.usetex": True, "font.family": "serif",
        "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext}"
                               r"\usepackage{amsmath,amssymb}"})
else:  # no TeX installation: same layout, TrueType sans-serif labels
    PAPER_RC.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "sans",
        "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
        "mathtext.fallback": "stixsans"})
plt.rcParams.update(PAPER_RC)


def _sci(v: float, floor: float = 1e-16) -> str:
    """Format a non-negative number as LaTeX math ``$a\\times10^{b}$``.

    Numerical zeros / negatives (round-off below ``floor``) are shown as
    ``$<10^{-16}$`` so spurious negative KLs do not appear in the paper.
    """
    v = float(v)
    if not np.isfinite(v) or v < floor:
        return r"$<\!10^{-16}$"
    exp = int(np.floor(np.log10(v)))
    mant = v / (10.0 ** exp)
    return f"${mant:.2f}\\times10^{{{exp}}}$"


# --------------------------------------------------------------------------- #
def exp_convergence():
    """KL and TV vs. boost scale C, with alpha coupled as alpha = C + gap."""
    rng = np.random.default_rng(SEED)
    Cs = np.arange(2, 31, 2, dtype=float)
    # couple the two scales so BOTH diverge: alpha = 2C + 4, hence both the
    # matched-unit error (~e^{-C}) and the cross-talk (~e^{C-alpha}=e^{-C-4})
    # vanish together.
    def alpha_of(C):
        return 2.0 * C + 4.0
    ns = [2, 3, 4, 5]
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.5), layout="constrained")
    for n, col, mk in zip(ns, COLORS, MARKERS):
        P = ru.smooth(ru.random_pmf(n, rng), eps=1e-3)
        kls, tvs = [], []
        for C in Cs:
            W, b, eta = ru.build_construction(P, alpha=alpha_of(C), C=C)
            Q = ru.rbm_marginal_closedform(W, b, eta)
            kls.append(ru.kl_divergence(P, Q))
            tvs.append(ru.total_variation(P, Q))
        out[n] = {"C": Cs.tolist(), "alpha": [alpha_of(C) for C in Cs],
                  "KL": kls, "TV": tvs}
        axes[0].semilogy(Cs, np.maximum(kls, 1e-18), marker=mk, color=col, label=f"$n={n}$")
        axes[1].semilogy(Cs, np.maximum(tvs, 1e-18), marker=mk, color=col, label=f"$n={n}$")
    axes[0].set_ylabel(r"$\mathrm{KL}(\mathbb{P}\,\|\,\mathbb{Q})$")
    axes[1].set_ylabel(r"$\|\mathbb{P}-\mathbb{Q}\|_{\mathrm{TV}}$")
    for ax in axes:
        ax.set_xlabel("boost scale $C$")
        ax.set_xticks([10, 20, 30])
        ax.set_yticks([1e0, 1e-5, 1e-10, 1e-15])
        ax.minorticks_off()
        ax.grid(True, alpha=0.4)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=len(ns))
    fig.savefig(os.path.join(RESULTS, "conv.pdf"))
    plt.close(fig)

    # LaTeX table for a representative n
    nrep = 4
    rows = []
    for i, C in enumerate(Cs):
        if int(C) % 4 == 0 or C == Cs[0]:
            rows.append((C, out[nrep]["alpha"][i], out[nrep]["KL"][i],
                         out[nrep]["TV"][i]))
    with open(os.path.join(RESULTS, "conv_table.tex"), "w") as f:
        f.write("\\begin{tabular}{rrll}\n\\toprule\n")
        f.write("$C$ & $\\alpha$ & $\\mathrm{KL}(\\mathbb{P}\\,\\|\\,\\mathbb{Q})$ & "
                "$\\|\\mathbb{P}-\\mathbb{Q}\\|_{\\mathrm{TV}}$\\\\\n\\midrule\n")
        for C, a, kl, tv in rows:
            f.write(f"{C:.0f} & {a:.0f} & {_sci(kl)} & {_sci(tv)}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    return out


# --------------------------------------------------------------------------- #
def exp_two_scale():
    """Single scale is insufficient: raising only alpha (C=0) plateaus at the
    background floor (1+P)/(2^n+1); jointly raising C removes it."""
    rng = np.random.default_rng(SEED + 1)
    n = 3
    P = ru.smooth(ru.random_pmf(n, rng), eps=1e-3)
    m = 2 ** n
    alphas = np.arange(2, 41, 2, dtype=float)

    tv_C0, tv_joint = [], []
    for a in alphas:
        # no boost
        W, b, eta = ru.build_construction(P, alpha=a, C=0.0)
        tv_C0.append(ru.total_variation(P, ru.rbm_marginal_closedform(W, b, eta)))
        # joint boost: C grows with alpha (gap = alpha/2 also diverges)
        C = a / 2.0
        W, b, eta = ru.build_construction(P, alpha=a, C=C)
        tv_joint.append(ru.total_variation(P, ru.rbm_marginal_closedform(W, b, eta)))

    # analytic floor for C=0, alpha->inf : Q(x) = (1+P(x))/(2^n+1)
    Q_floor = (1.0 + P) / (m + 1.0)
    floor = ru.total_variation(P, Q_floor)

    fig, ax = plt.subplots(figsize=(COL_W, 1.3), layout="constrained")
    ax.semilogy(alphas, np.maximum(tv_C0, 1e-18), marker="s", color=COLORS[1],
                label=r"$C=0$")
    ax.semilogy(alphas, np.maximum(tv_joint, 1e-18), marker="o", color=COLORS[0],
                label=r"$C=\alpha/2$")
    ax.axhline(floor, ls="--", color=COLORS[4], label="floor")
    ax.set_xlabel(r"separation scale $\alpha$")
    ax.set_ylabel(r"$\|\mathbb{P}-\mathbb{Q}\|_{\mathrm{TV}}$")
    ax.set_yticks([1e0, 1e-3, 1e-6, 1e-9])
    ax.minorticks_off()
    ax.grid(True, alpha=0.4)
    fig.legend(loc="outside upper center", ncol=3)
    fig.savefig(os.path.join(RESULTS, "two_scale.pdf"))
    plt.close(fig)
    return {"alpha": alphas.tolist(), "tv_C0": tv_C0,
            "tv_joint": tv_joint, "floor": floor}


# --------------------------------------------------------------------------- #
def exp_fit():
    """A structured n=3 target vs. the RBM marginal at a moderate setting."""
    n = 3
    # bimodal: mass on 000 and 111 plus a ramp -- nothing special, just structured
    raw = np.array([8., 1., 1., 2., 1., 2., 2., 7.])
    P = raw / raw.sum()
    W, b, eta = ru.build_construction(P, alpha=24.0, C=12.0)
    Q = ru.rbm_marginal_closedform(W, b, eta)
    Qp = None
    if ru.HAVE_PXPY and n + 2 ** n <= 21:
        Qp, _ = ru.rbm_marginal_pxpy(W, b, eta)

    labels = [format(k, f"0{n}b")[::-1] for k in range(2 ** n)]  # LSB-first label
    x = np.arange(2 ** n)
    fig, ax = plt.subplots(figsize=(COL_W, 2.0), layout="constrained")
    ax.bar(x - 0.2, P, width=0.4, color=COLORS[0], label="target $P$")
    ax.bar(x + 0.2, Q, width=0.4, color=COLORS[1], hatch="///",
           label=r"RBM marginal $Q$")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45)
    ax.set_xlabel("visible state $x$"); ax.set_ylabel("probability")
    ax.legend()
    fig.savefig(os.path.join(RESULTS, "fit.pdf"))
    plt.close(fig)
    return {"P": P.tolist(), "Q": Q.tolist(),
            "Q_pxpy": (Qp.tolist() if Qp is not None else None),
            "TV": ru.total_variation(P, Q)}


# --------------------------------------------------------------------------- #
def exp_pxpy_check():
    """pxpy exact inference vs. closed form, for n = 1..4."""
    rng = np.random.default_rng(SEED + 2)
    rows = []
    for n in range(1, 5):
        if not ru.HAVE_PXPY or n + 2 ** n > 21:
            continue
        P = ru.smooth(ru.random_pmf(n, rng), eps=1e-2)
        W, b, eta = ru.build_construction(P, alpha=40.0, C=10.0)
        Qc = ru.rbm_marginal_closedform(W, b, eta)
        Qp, lnZ = ru.rbm_marginal_pxpy(W, b, eta)
        # independent closed-form lnZ for comparison
        A = ru.all_states(n) @ W + b
        logF = np.logaddexp(0.0, A).sum(axis=1)
        lnZc = float(np.log(np.exp(logF - logF.max()).sum()) + logF.max())
        rows.append({"n": n, "m": 2 ** n,
                     "max_dQ": float(np.abs(Qc - Qp).max()),
                     "dlnZ": float(abs(lnZ - lnZc)),
                     "KL": ru.kl_divergence(P, Qp)})
    with open(os.path.join(RESULTS, "exact_check.tex"), "w") as f:
        f.write("\\begin{tabular}{rrlll}\n\\toprule\n")
        f.write("$n$ & $m=2^n$ & "
                "$\\max_x|\\mathbb{Q}_{\\mathrm{cf}}-\\mathbb{Q}_{\\mathrm{exact}}|$ "
                "& $|\\ln Z_{\\mathrm{cf}}-\\ln Z_{\\mathrm{exact}}|$ "
                "& $\\mathrm{KL}(\\mathbb{P}\\,\\|\\,\\mathbb{Q}_{\\mathrm{exact}})$"
                "\\\\\n\\midrule\n")
        for r in rows:
            f.write(f"{r['n']} & {r['m']} & {_sci(r['max_dQ'])} & "
                    f"{_sci(r['dlnZ'])} & {_sci(r['KL'])}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    return rows


# --------------------------------------------------------------------------- #
def exp_support_check():
    """Corollary 1: the support-only construction (one unit per support state,
    m = |S| < 2^n) is a genuine RBM and meets the finite-size bound.

    For a target supported on half the cube, build the RBM with k = |S| hidden
    units, verify closed-form == pxpy exact inference (so it *is* an RBM), and
    check KL(P||Q) against the corollary bound eps + e (2^n - k) e^{-C}.
    """
    rng = np.random.default_rng(SEED + 5)
    alpha, C = 40.0, 10.0
    rows = []
    for n in range(3, 6):
        m_full = 2 ** n
        k = m_full // 2                          # support half the cube
        if n + k > 21:                           # keep pxpy enumeration feasible
            continue
        supp = np.sort(rng.choice(m_full, size=k, replace=False))
        weights = rng.random(k) + 0.1
        Pvals = weights / weights.sum()
        P = np.zeros(m_full)
        P[supp] = Pvals
        states = ru.all_states(n)[supp]

        W, b, eta = ru.build_construction_support(states, Pvals, alpha, C)
        Qc = ru.rbm_marginal_closedform(W, b, eta)
        Qp, _ = ru.rbm_marginal_pxpy(W, b, eta)

        Pmin = float(Pvals.min())
        eps = np.exp(-C) / Pmin + np.exp(C - alpha)
        bound = eps + np.e * (m_full - k) * np.exp(-C)
        rows.append({"n": n, "k": k, "m_full": m_full,
                     "max_dQ": float(np.abs(Qc - Qp).max()),
                     "KL": ru.kl_divergence(P, Qc),
                     "bound": float(bound)})

    with open(os.path.join(RESULTS, "support_check.tex"), "w") as f:
        f.write("\\begin{tabular}{rrlll}\n\\toprule\n")
        f.write("$n$ & $|S|=k$ & "
                "$\\max_x|\\mathbb{Q}_{\\mathrm{cf}}-\\mathbb{Q}_{\\mathrm{exact}}|$ "
                "& $\\mathrm{KL}(\\mathbb{P}\\,\\|\\,\\mathbb{Q})$ & bound (Cor.~1)"
                "\\\\\n\\midrule\n")
        for r in rows:
            f.write(f"{r['n']} & {r['k']} & {_sci(r['max_dQ'])} & "
                    f"{_sci(r['KL'])} & {_sci(r['bound'])}\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    return rows


# --------------------------------------------------------------------------- #
def main():
    print(f"pxpy available: {ru.HAVE_PXPY}")
    results = {}
    print("[1/5] convergence ..."); results["convergence"] = exp_convergence()
    print("[2/5] two-scale ...");    results["two_scale"]   = exp_two_scale()
    print("[3/5] fit ...");          results["fit"]         = exp_fit()
    print("[4/5] pxpy check ...");   results["pxpy_check"]  = exp_pxpy_check()
    print("[5/5] support check ..."); results["support_check"] = exp_support_check()

    with open(os.path.join(RESULTS, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # console summary
    print("\n=== pxpy vs closed form ===")
    for r in results["pxpy_check"]:
        print(f"  n={r['n']} m={r['m']}: max|dQ|={r['max_dQ']:.1e} "
              f"dlnZ={r['dlnZ']:.1e} KL={r['KL']:.1e}")
    print("\n=== support-only construction (Cor. 1) ===")
    for r in results["support_check"]:
        print(f"  n={r['n']} k={r['k']}/{r['m_full']}: max|dQ|={r['max_dQ']:.1e} "
              f"KL={r['KL']:.1e} bound={r['bound']:.1e}")
    print("\n=== convergence (n=4) ===")
    c = results["convergence"]["4"] if "4" in results["convergence"] else results["convergence"][4]
    for i in range(0, len(c["C"]), 3):
        print(f"  C={c['C'][i]:.0f} alpha={c['alpha'][i]:.0f}: "
              f"KL={c['KL'][i]:.2e} TV={c['TV'][i]:.2e}")
    print(f"\n=== two-scale floor (TV when only alpha grows, C=0): "
          f"{results['two_scale']['floor']:.3e} ===")
    print(f"fit TV (n=3): {results['fit']['TV']:.2e}")
    print("\nWrote figures + tables to", RESULTS)


if __name__ == "__main__":
    main()
