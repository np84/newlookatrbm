"""
rbm_universal.py
================

Constructive universal-approximation theorem for Restricted Boltzmann
Machines (RBMs) with ``n`` visible and ``m = 2**n`` hidden binary units.

This module implements the *completed* construction described in the
accompanying paper (``paper/main.tex``).  For an arbitrary target probability
mass function ``P`` on ``{0,1}^n`` it builds RBM parameters ``(W, b, eta)`` such
that the visible marginal ``Q`` of the RBM converges to ``P`` as two scale
parameters grow:

    * ``alpha`` -- the *separation* scale (matched-filter gain), and
    * ``C``     -- the *boost* scale (amplitude of the active hidden unit).

The key identity that the construction realises is, for the hidden unit
``h`` that is tied to visible state ``x^(h)``,

    a_h(x) = C + log P(x^(h)) - alpha * d_H(x, x^(h)) ,

where ``d_H`` is the Hamming distance.  With ``eta = 0`` the RBM visible
marginal is the free-energy form

    Q(x) = (1/Z) * prod_h ( 1 + exp(a_h(x)) ) .

Taking ``alpha -> inf`` (so every non-matching unit switches off) and then
``C -> inf`` (so the matched unit dominates the constant "+1" background)
yields ``Q -> P``.

Two independent evaluators of ``Q`` are provided:

    * :func:`rbm_marginal_closedform` -- the closed-form free energy (NumPy
      only, scales to large ``n``);
    * :func:`rbm_marginal_ugm` -- builds the RBM as an honest pairwise Markov
      random field in **ugm** and reads ``Q`` off ugm's *exact* partition
      function and log-potentials.  This is the ground-truth cross-check.

The two agree to machine precision (see ``experiments.py``).

Author: Nico Piatkowski (Hybrid Intelligence, Fraunhofer IAIS).
License: PolyForm Noncommercial 1.0.0.
"""

from __future__ import annotations

import os
import sys
import itertools
import numpy as np

# --------------------------------------------------------------------------- #
# Optional ``ugm`` import.  ``ugm`` is the small self-contained MRF engine that
# ships alongside these experiments (see the ``ugm/`` package); if it is not on
# the regular import path we add a couple of sensible default locations.  The
# closed-form evaluator works without it; only rbm_marginal_ugm needs it.
# --------------------------------------------------------------------------- #
def _try_import_ugm():
    try:
        import ugm  # noqa: F401
        return True
    except Exception:
        pass
    candidates = []
    env = os.environ.get("UGM_PATH")
    if env:
        candidates.append(env)
    here = os.path.dirname(os.path.abspath(__file__))
    candidates += [here, os.path.join(here, "..")]
    for c in candidates:
        c = os.path.abspath(c)
        if os.path.isdir(c) and c not in sys.path:
            sys.path.insert(0, c)
            try:
                import ugm  # noqa: F401
                return True
            except Exception:
                sys.path.remove(c)
    return False


HAVE_UGM = _try_import_ugm()


# --------------------------------------------------------------------------- #
# Bit / state helpers
# --------------------------------------------------------------------------- #
def binary_expansion(k: int, n: int) -> np.ndarray:
    """LSB-first ``n``-bit binary expansion of integer ``k`` as a float vector.

    Bit ``v`` equals ``(k >> v) & 1``.  The ordering is merely a labelling of
    which hidden unit is tied to which visible state and is immaterial to the
    theorem; we fix it for reproducibility.
    """
    return np.array([(k >> v) & 1 for v in range(n)], dtype=float)


def all_states(n: int) -> np.ndarray:
    """All ``2**n`` binary states as rows (LSB-first), shape ``(2**n, n)``."""
    return np.array([binary_expansion(k, n) for k in range(2 ** n)], dtype=float)


# --------------------------------------------------------------------------- #
# The construction
# --------------------------------------------------------------------------- #
def build_construction(P: np.ndarray, alpha: float, C: float):
    """Return RBM parameters ``(W, b, eta)`` realising the target ``P``.

    Parameters
    ----------
    P : (2**n,) array
        Target pmf on ``{0,1}^n``, indexed by the integer value of the state
        (LSB-first, consistent with :func:`binary_expansion`).
    alpha : float
        Separation scale (> 0).  Controls how fast non-matching hidden units
        switch off; equals the per-Hamming-step log-penalty.
    C : float
        Boost scale (>= 0).  Lifts the matched hidden unit above the constant
        background.

    Returns
    -------
    W : (n, m) array          edge weights, W[v, h] between visible v, hidden h
    b : (m,) array            hidden biases
    eta : (n,) array          visible biases (identically zero here)
    """
    P = np.asarray(P, dtype=float)
    m = P.size
    n = int(round(np.log2(m)))
    assert 2 ** n == m, "P must have length 2**n"

    X = all_states(n)                      # (m, n): X[h] is the state tied to unit h
    logP = np.log(P)                       # may be -inf where P==0 (handled by caller)

    W = np.empty((n, m))
    b = np.empty(m)
    for h in range(m):
        xh = X[h]
        # matched filter: +alpha where bit is 1, -alpha where bit is 0
        W[:, h] = alpha * (2.0 * xh - 1.0)
        # bias absorbs the constant alpha*||xh||_1 and adds boost C + log P(xh)
        b[h] = C + logP[h] - alpha * xh.sum()
    eta = np.zeros(n)
    return W, b, eta


def build_construction_support(states, P_vals, alpha: float, C: float):
    """Support-only construction (Corollary 1): one hidden unit per support state.

    Realises the same matched-filter map as :func:`build_construction` but places
    a hidden unit only on the ``k`` states that carry mass, giving an RBM with
    ``m = k`` hidden units instead of ``2**n``.  Off-support states are covered
    only by the constant ``1 + e^{a_h}`` background of the free-energy product.

    Parameters
    ----------
    states : (k, n) array
        The support states (rows, LSB-first): every ``x`` with ``P(x) > 0``.
    P_vals : (k,) array
        The target probabilities ``P(x)`` on those states.
    alpha, C : float
        Separation and boost scales, as in :func:`build_construction`.

    Returns
    -------
    W : (n, k) array, b : (k,) array, eta : (n,) array
    """
    states = np.asarray(states, dtype=float)
    P_vals = np.asarray(P_vals, dtype=float)
    k, n = states.shape
    W = np.empty((n, k))
    b = np.empty(k)
    for i in range(k):
        xi = states[i]
        W[:, i] = alpha * (2.0 * xi - 1.0)
        b[i] = C + np.log(P_vals[i]) - alpha * xi.sum()
    eta = np.zeros(n)
    return W, b, eta


def hidden_inputs(W, b, eta, x):
    """Vector ``a_h(x) = b_h + sum_v W[v,h] x_v`` for a single visible ``x``."""
    return b + x @ W


# --------------------------------------------------------------------------- #
# Closed-form visible marginal (free energy)
# --------------------------------------------------------------------------- #
def rbm_marginal_closedform(W, b, eta) -> np.ndarray:
    """Exact RBM visible marginal ``Q`` via the free-energy product form.

    ``Q(x) = (1/Z) exp(eta.x) prod_h (1 + exp(a_h(x)))``.  Uses log-sum-exp for
    numerical stability, so it is safe for the large weights used here.
    """
    n = W.shape[0]
    X = all_states(n)                       # (2**n, n)
    A = X @ W + b                           # (2**n, m): a_h(x) for every x
    # log free energy:  eta.x + sum_h softplus(a_h(x))
    logF = X @ eta + np.logaddexp(0.0, A).sum(axis=1)
    logF -= logF.max()
    Q = np.exp(logF)
    Q /= Q.sum()
    return Q


# --------------------------------------------------------------------------- #
# ugm evaluator: build the RBM as a pairwise MRF and use exact inference
# --------------------------------------------------------------------------- #
def build_ugm_model(W, b, eta):
    """Build the RBM as an overcomplete pairwise MRF in ``ugm``.

    Variables ``0..n-1`` are visible, ``n..n+m-1`` are hidden.  Each
    visible-hidden pair is an edge clique; each hidden (and, if non-zero, each
    visible) unit gets a singleton clique.  Clique-state indices run
    first-member-fastest.
    """
    if not HAVE_UGM:
        raise RuntimeError("ugm is not importable; set UGM_PATH.")
    import ugm

    n, m = W.shape
    cliques = []
    blocks = []          # parallel list of weight blocks

    # edge cliques [v, n+h]: potential = W[v,h] on the (x_v=1, y_h=1) state
    for v in range(n):
        for h in range(m):
            cliques.append([v, n + h])
            blk = np.zeros(4)            # index = x_v + 2*y_h
            blk[3] = W[v, h]             # x_v=1, y_h=1
            blocks.append(blk)
    # hidden singleton cliques [n+h]: potential = b_h on state 1
    for h in range(m):
        cliques.append([n + h])
        blocks.append(np.array([0.0, b[h]]))
    # visible singleton cliques [v]: potential = eta_v on state 1 (only if used)
    for v in range(n):
        if eta[v] != 0.0:
            cliques.append([v])
            blocks.append(np.array([0.0, eta[v]]))

    nstates = np.full(n + m, 2, dtype=np.uint64)
    model = ugm.model(cliques, nstates, inference="exact")
    w = ugm.weights(model)
    w[:] = np.concatenate(blocks)
    return model, n, m


def rbm_marginal_ugm(W, b, eta, max_total_vars: int = 21) -> np.ndarray:
    """RBM visible marginal computed through ``ugm``'s *exact* inference engine.

    ``Q(x) = sum_y exp(score([x,y]) - lnZ)`` where ``score`` is ugm's
    log-potential ``<w, phi>`` and ``lnZ`` is ugm's exact log-partition.
    Enumerates the joint state space, so it is restricted to small models
    (``n + m <= max_total_vars``); for larger ``n`` use the closed form, which
    we have shown to agree to machine precision.
    """
    if not HAVE_UGM:
        raise RuntimeError("ugm is not importable; set UGM_PATH.")
    import ugm

    n, m = W.shape
    total = n + m
    if total > max_total_vars:
        raise ValueError(
            f"n+m={total} > max_total_vars={max_total_vars}; refusing to "
            f"enumerate 2^{total} joint states."
        )
    model, _, _ = build_ugm_model(W, b, eta)
    lnZ = ugm.infer(model, task="partition")

    joint = np.array(list(itertools.product([0, 1], repeat=total)), dtype=np.uint16)
    scores = np.asarray(ugm.score(model, joint)).ravel()
    pj = np.exp(scores - lnZ)

    Q = np.zeros(2 ** n)
    vis_int = joint[:, :n].astype(int) @ (1 << np.arange(n))   # LSB-first
    np.add.at(Q, vis_int, pj)
    return Q, lnZ


# --------------------------------------------------------------------------- #
# Divergences
# --------------------------------------------------------------------------- #
def total_variation(P, Q) -> float:
    return 0.5 * float(np.abs(np.asarray(P) - np.asarray(Q)).sum())


def kl_divergence(P, Q, eps: float = 1e-300) -> float:
    """KL(P || Q).  Terms with P==0 contribute 0."""
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    mask = P > 0
    return float(np.sum(P[mask] * np.log(P[mask] / np.maximum(Q[mask], eps))))


# --------------------------------------------------------------------------- #
# Target-distribution helpers
# --------------------------------------------------------------------------- #
def random_pmf(n: int, rng: np.random.Generator, floor: float = 0.0) -> np.ndarray:
    P = rng.random(2 ** n) + floor
    return P / P.sum()


def smooth(P: np.ndarray, eps: float) -> np.ndarray:
    """(1-eps) P + eps * Uniform -- gives full support so log P is finite."""
    m = P.size
    return (1.0 - eps) * P + eps * np.full(m, 1.0 / m)


if __name__ == "__main__":
    # tiny self-test
    rng = np.random.default_rng(0)
    for n in (2, 3):
        P = random_pmf(n, rng, floor=0.05)
        W, b, eta = build_construction(P, alpha=80.0, C=20.0)
        Q = rbm_marginal_closedform(W, b, eta)
        print(f"n={n}  TV={total_variation(P, Q):.2e}  KL={kl_divergence(P, Q):.2e}")
        if HAVE_UGM and n + 2 ** n <= 21:
            Qp, lnZ = rbm_marginal_ugm(W, b, eta)
            print(f"      ugm vs closed-form max|dQ| = {np.abs(Q - Qp).max():.2e}")
