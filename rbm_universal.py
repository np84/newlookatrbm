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

The construction itself is part of **pxpy** (``pxpy.rbm_closed_form`` on a
generative RBM, ``pxpy.rbm(n, 0, m)``), which stores the RBM as an honest
pairwise Markov random field.  This module wraps such a model (:class:`RBM`)
and gives two independent evaluators of ``Q``:

    * :meth:`RBM.marginal` -- the closed-form free energy above, from the
      RBM's parameters ``(W, b, eta)`` (:func:`rbm_marginal_closedform`);
    * :meth:`RBM.marginal_pxpy` -- ``Q`` read off pxpy's *exact* partition
      function and log-potentials of the Markov random field.  This is the
      ground-truth cross-check.

The two agree to machine precision (see ``experiments.py``).

Author: Nico Piatkowski (Hybrid Intelligence, Fraunhofer IAIS).
License: PolyForm Noncommercial 1.0.0.
"""

from __future__ import annotations

import numpy as np
import pxpy

nat = pxpy.nat


# --------------------------------------------------------------------------- #
# Bit / state helpers
# --------------------------------------------------------------------------- #
def all_states(n: int) -> np.ndarray:
    """All ``2**n`` binary states as rows (LSB-first), shape ``(2**n, n)``.

    Row ``k`` is the binary expansion of ``k``: bit ``v`` equals
    ``(k >> v) & 1``.  The ordering is merely a labelling of which hidden unit
    is tied to which visible state and is immaterial to the theorem.
    """
    return ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)


# --------------------------------------------------------------------------- #
# Closed-form visible marginal (free energy)
# --------------------------------------------------------------------------- #
def rbm_marginal_closedform(W, b, eta) -> np.ndarray:
    """Exact RBM visible marginal ``Q`` via the free-energy product form.

    ``Q(x) = (1/Z) exp(eta.x) prod_h (1 + exp(a_h(x)))``.  Uses log-sum-exp for
    numerical stability, so it is safe for the large weights used here.
    """
    X = all_states(W.shape[0])              # (2**n, n)
    # log free energy:  eta.x + sum_h softplus(a_h(x))
    logF = X @ eta + np.logaddexp(0.0, X @ W + b).sum(axis=1)
    return np.exp(logF - np.logaddexp.reduce(logF))


# --------------------------------------------------------------------------- #
# A binary RBM as a pxpy model
# --------------------------------------------------------------------------- #
class RBM:
    """A binary RBM stored as a pxpy model (a pairwise Markov random field).

    ``model`` is a generative RBM of pxpy (``pxpy.rbm(n, 0, m)``): vertices
    ``0..n-1`` are visible, ``n..n+m-1`` hidden; every visible-hidden pair is
    an edge clique and every unit has a singleton clique.  ``W`` (n, m), ``b``
    (m,) and ``eta`` (n,) are its edge weights, hidden and visible biases.
    """

    def __init__(self, model, n):
        self.model = model
        self.n = int(n)
        self.W, self.b, self.eta = pxpy.rbm_parameters(model, self.n)

    @property
    def n_hidden(self):
        return self.W.shape[1]

    def marginal(self) -> np.ndarray:
        """Visible marginal over all ``2**n`` states from the free energy."""
        return rbm_marginal_closedform(self.W, self.b, self.eta)

    def marginal_pxpy(self, max_total_vars: int = 21):
        """Visible marginal through pxpy's *exact* inference engine.

        ``Q(x) = sum_y exp(score([x,y]) - lnZ)`` where ``score`` is pxpy's
        log-potential ``<w, phi>`` and ``lnZ`` is pxpy's exact log-partition.
        Enumerates the joint state space, so it is restricted to small models
        (``n + m <= max_total_vars``).  Returns ``(Q, lnZ)``.
        """
        total = self.n + self.n_hidden
        if total > max_total_vars:
            raise ValueError(
                f"n+m={total} > max_total_vars={max_total_vars}; refusing to "
                f"enumerate 2^{total} joint states."
            )
        nat.select_infer(self.model, inference="exact")
        lnZ = float(nat.infer(self.model, task="partition"))
        joint = ((np.arange(2 ** total)[:, None] >> np.arange(total)) & 1).astype(np.uint16)
        pj = np.exp(np.asarray(nat.score(self.model, joint)).ravel() - lnZ)
        vis_int = np.arange(2 ** total) & (2 ** self.n - 1)        # LSB-first
        return np.bincount(vis_int, weights=pj, minlength=2 ** self.n), lnZ


# --------------------------------------------------------------------------- #
# The construction
# --------------------------------------------------------------------------- #
def build_construction_support(states, P_vals, alpha: float, C: float) -> RBM:
    """Support-only construction (Corollary 1): one hidden unit per support state.

    Hidden unit ``i`` is tied to the state ``states[i]`` with ``P_vals[i] > 0``:
    ``W[:, i] = alpha (2 states[i] - 1)`` and ``b[i] = C + log P_vals[i] -
    alpha ||states[i]||_1`` (``eta = 0``), written by ``pxpy.rbm_closed_form``.
    Off-support states are covered only by the constant ``1 + e^{a_h}``
    background of the free-energy product.

    Parameters
    ----------
    states : (k, n) array
        The support states (rows, LSB-first): every ``x`` with ``P(x) > 0``.
    P_vals : (k,) array
        The target probabilities ``P(x)`` on those states.
    alpha : float
        Separation scale (> 0): how fast non-matching hidden units switch
        off; the per-Hamming-step log-penalty.
    C : float
        Boost scale (>= 0): lifts the matched hidden unit above the constant
        background.
    """
    states = np.asarray(states)
    k, n = states.shape
    model = pxpy.rbm(n, 0, k)
    pxpy.rbm_closed_form(model, prototypes=states, mass=P_vals, alpha=alpha, boost=C)
    return RBM(model, n)


def build_construction(P: np.ndarray, alpha: float, C: float) -> RBM:
    """The RBM of Definition 1 realising the target ``P``: ``m = 2**n`` hidden
    units, one per state.  ``P`` is a pmf on ``{0,1}^n`` indexed by the integer
    value of the state (LSB-first, see :func:`all_states`)."""
    P = np.asarray(P, dtype=float)
    n = int(round(np.log2(P.size)))
    assert 2 ** n == P.size, "P must have length 2**n"
    return build_construction_support(all_states(n), P, alpha, C)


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
        rbm = build_construction(P, alpha=80.0, C=20.0)
        Q = rbm.marginal()
        print(f"n={n}  TV={total_variation(P, Q):.2e}  KL={kl_divergence(P, Q):.2e}")
        Qp, lnZ = rbm.marginal_pxpy()
        print(f"      pxpy vs closed-form max|dQ| = {np.abs(Q - Qp).max():.2e}")
