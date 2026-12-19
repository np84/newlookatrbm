"""
rbm_kde.py
==========

A training-free, O(N) estimator for RBMs -- the *Parzen RBM*.

This is the data-driven specialisation of the matched-filter construction in
``rbm_universal.py``.  Given a data set ``D`` of ``N`` binary vectors, we place
one hidden unit on each distinct observed point ``x^(i)`` (with empirical
frequency ``p_hat_i = count_i / N``) and set, with separation scale ``alpha``
and boost scale ``C``,

    W[v,i] = alpha * (2 * x^(i)[v] - 1)
    b[i]   = C + log p_hat_i - alpha * ||x^(i)||_1
    eta    = 0 .

By the matched-filter identity the input to unit ``i`` is
``a_i(x) = C + log p_hat_i - alpha * d_H(x, x^(i))``, and (to first order) the
RBM visible marginal is

    Q(x)  ~  1  +  e^C * sum_i p_hat_i * exp(-alpha * d_H(x, x^(i))) ,

i.e. a uniform background plus a **kernel density estimate** on the Boolean
cube with the exponential Hamming kernel ``K_alpha(x,x') = exp(-alpha d_H)``.
Thus ``alpha`` is an inverse bandwidth and ``C`` a data-vs-uniform smoothing
strength.

Relation to maximum likelihood (see the paper):
  * ``C, alpha -> inf``  : Q -> the empirical distribution = a global maximiser
    of the RBM log-likelihood (the exact, intractable MLE), reached in closed
    form;
  * finite ``C``         : MAP under a symmetric Dirichlet (Laplace) prior;
  * finite ``alpha``     : a Parzen/kernel-smoothed MLE.

"Training" is a single pass over the data (count + write weights): O(N * n)
time and O(k * n) space, ``k`` = number of distinct points.  No gradients, no
contrastive divergence, no partition function in the loop.

Author: Nico Piatkowski (Hybrid Intelligence, Fraunhofer IAIS).
License: PolyForm Noncommercial 1.0.0.
"""

from __future__ import annotations

import numpy as np

import rbm_universal as ru   # closed-form marginal, pxpy realisation, divergences


# --------------------------------------------------------------------------- #
class ParzenRBM:
    """An RBM whose weights are fixed in closed form from data.

    Attributes
    ----------
    W : (n, k)   edge weights (one hidden unit per distinct prototype)
    b : (k,)     hidden biases
    eta : (n,)   visible biases (zero by default)
    prototypes : (k, n)   the distinct observed points (hidden-unit centres)
    counts : (k,)         their multiplicities in the data
    alpha, C : float      the two scales
    """

    def __init__(self, W, b, eta, prototypes, counts, alpha, C):
        self.W = W
        self.b = b
        self.eta = eta
        self.prototypes = prototypes
        self.counts = counts
        self.alpha = float(alpha)
        self.C = float(C)

    @property
    def n(self):
        return self.W.shape[0]

    @property
    def n_hidden(self):
        return self.W.shape[1]

    # ----- energies -------------------------------------------------------- #
    def hidden_input(self, X):
        """a_i(x) = b_i + sum_v W[v,i] x_v, for a batch X of shape (M, n)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return X @ self.W + self.b                      # (M, k)

    def free_energy(self, X):
        """F(x) = eta.x + sum_i softplus(a_i(x));  Q(x) is proportional to e^{F(x)}."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        A = X @ self.W + self.b
        return X @ self.eta + np.logaddexp(0.0, A).sum(axis=1)   # (M,)

    # ----- exact quantities (small n only) --------------------------------- #
    def log_partition_exact(self):
        F = self.free_energy(ru.all_states(self.n))
        mx = F.max()
        return float(np.log(np.exp(F - mx).sum()) + mx)

    def marginal_exact(self):
        """Full normalised visible marginal Q over all 2**n states (small n)."""
        return ru.rbm_marginal_closedform(self.W, self.b, self.eta)

    # ----- pseudo-log-likelihood (tractable for any n) --------------------- #
    def pseudo_loglik(self, X, per_point=False):
        """Besag pseudo-log-likelihood (1/n) sum_v log P(x_v | x_{-v}) per pixel.

        No partition function needed.  Uses the identity
        log P(x_v|x_{-v}) = -softplus(F(x^{flip v}) - F(x)) and computes all n
        single-bit flips incrementally from the base hidden input.  With
        ``per_point=True`` returns the (M,) array of per-example values (for
        paired significance tests); otherwise their mean.
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        M, n = X.shape
        vals = np.empty(M)
        for m in range(M):
            x = X[m]
            a = x @ self.W + self.b                     # (k,)
            base = self.eta @ x + np.logaddexp(0.0, a).sum()
            # flipping bit v changes a by (1 - 2 x_v) * W[v, :]
            sign = (1.0 - 2.0 * x)                       # (n,)
            dEta = sign * self.eta                       # change in eta.x per flip
            pll = 0.0
            for v in range(n):
                a_flip = a + sign[v] * self.W[v]
                F_flip = (self.eta @ x + dEta[v]) + np.logaddexp(0.0, a_flip).sum()
                pll += -np.logaddexp(0.0, F_flip - base)  # = log P(x_v | x_{-v})
            vals[m] = pll / n
        return vals if per_point else float(vals.mean())

    # ----- conditional generation (inpainting) ---------------------------- #
    def complete(self, X, observed_mask, alpha=None):
        """Fill unobserved bits by kernel-weighted nearest-prototype readout.

        Conditioning the Parzen RBM on the observed coordinates and reading out
        the unobserved ones gives a Nadaraya--Watson estimator: weight each
        prototype by ``p_hat_i * exp(-alpha * d_H(x_obs, proto_i,obs))`` and
        predict the unobserved bits by the weighted prototype average
        (thresholded at 1/2).  This is the model's content-addressable /
        inpainting behaviour and, unlike free Gibbs sampling, it is robust in
        high dimension because the observed pixels anchor the recall.
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        a = self.alpha if alpha is None else alpha
        obs = np.asarray(observed_mask, bool)
        P = self.prototypes
        logp = np.log(self.counts / self.counts.sum())
        dobs = (X[:, obs][:, None, :] != P[None, :, obs]).sum(axis=2)   # (M, k)
        logw = logp[None, :] - a * dobs
        logw -= logw.max(axis=1, keepdims=True)
        w = np.exp(logw); w /= w.sum(axis=1, keepdims=True)
        pred = w @ P                                                    # (M, n) soft
        out = X.copy()
        out[:, ~obs] = (pred[:, ~obs] > 0.5).astype(float)
        return out, pred

    # ----- sampling -------------------------------------------------------- #
    def gibbs_sample(self, n_samples, burn=200, thin=1, n_chains=None, rng=None,
                     init=None):
        """Block Gibbs sampling of the visible layer.  Returns (n_samples, n)."""
        rng = np.random.default_rng() if rng is None else rng
        n, k = self.W.shape
        n_chains = n_samples if n_chains is None else n_chains
        if init is None:
            x = (rng.random((n_chains, n)) < 0.5).astype(float)
        else:
            idx = rng.integers(0, init.shape[0], size=n_chains)
            x = np.asarray(init, float)[idx].copy()

        def sig(z):
            return 1.0 / (1.0 + np.exp(-z))

        out = []
        steps = burn + thin * int(np.ceil(n_samples / n_chains))
        for t in range(steps):
            ph = sig(x @ self.W + self.b)                # P(h=1|x): (chains, k)
            h = (rng.random(ph.shape) < ph).astype(float)
            px = sig(h @ self.W.T + self.eta)            # P(x=1|h): (chains, n)
            x = (rng.random(px.shape) < px).astype(float)
            if t >= burn and (t - burn) % thin == 0:
                out.append(x.copy())
        S = np.concatenate(out, axis=0)[:n_samples]
        return S


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Base measures (the prior over visible configurations).
#
# The visible marginal factorises as  Q(x) ~ base(x) * prod_h (1+exp(a_h(x))).
# Each hidden factor is >= 1, so hidden units can only *raise* mass (add bumps),
# never suppress unrealizable configurations -- the realizability prior must
# live in the base measure.  eta=0 gives the uniform base (every one of the 2^n
# configurations equally likely a priori): then concentrating the marginal on
# data needs a boost C >~ n*ln2.  A data-informed base shrinks that requirement
# and stops free samples drifting to uniform noise.
#   * 'uniform'   : base(x) = const                      (eta = 0)
#   * 'bernoulli' : base(x) = prod_v p_v^{x_v}(1-p_v)^{1-x_v}  (eta = log-odds);
#                   needs only C >~ n*H(p) < n*ln2.
# Both are pure RBMs (the base is encoded entirely in the visible biases eta;
# no visible-visible edges).  The per-unit bias absorbs log(base) at its
# prototype so the target distribution is unchanged.
# --------------------------------------------------------------------------- #
def fit(data, alpha, C, dedup=True, base="uniform"):
    """Build a :class:`ParzenRBM` from binary ``data`` of shape (N, n).

    O(N * n): deduplicate, count, write closed-form weights.  No iteration.
    ``base`` selects the prior over configurations: ``'uniform'`` (eta=0) or
    ``'bernoulli'`` (eta = per-pixel log-odds).  Both are pure RBMs.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError("data must be (N, n)")
    N, n = data.shape
    if dedup:
        proto, counts = np.unique(data, axis=0, return_counts=True)
    else:
        proto, counts = data, np.ones(N)
    phat = counts / counts.sum()
    W = (alpha * (2.0 * proto - 1.0)).T                 # (n, k)
    b = C + np.log(phat) - alpha * proto.sum(axis=1)    # (k,) matched-filter bias
    eta = np.zeros(n)
    if base == "bernoulli":
        p = np.clip(data.mean(0), 1e-3, 1 - 1e-3)
        eta = np.log(p / (1 - p))
        b = b - proto @ eta                             # absorb log(base) at prototypes
    elif base != "uniform":
        raise ValueError(f"unknown base {base!r}")
    m = ParzenRBM(W, b, eta, prototypes=proto, counts=counts, alpha=alpha, C=C)
    m.base = base
    return m


def cv_select(data, grid_alpha, grid_C, val_frac=0.2, rng=None, metric="pll"):
    """Pick (alpha, C) by held-out score; no knowledge of the true distribution.

    metric='pll' uses pseudo-log-likelihood (any n); metric='ll' uses exact
    held-out log-likelihood (small n only).  Returns (best_alpha, best_C, table).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    data = np.asarray(data, float)
    N = data.shape[0]
    perm = rng.permutation(N)
    n_val = max(1, int(val_frac * N))
    val, tr = data[perm[:n_val]], data[perm[n_val:]]
    table = {}
    best = (-np.inf, None)
    for C in grid_C:
        for a in grid_alpha:
            model = fit(tr, alpha=a, C=C)
            if metric == "ll":
                Q = model.marginal_exact()
                vi = (val.astype(int) @ (1 << np.arange(model.n)))
                score = float(np.mean(np.log(np.maximum(Q[vi], 1e-300))))
            else:
                score = model.pseudo_loglik(val)
            table[(a, C)] = score
            if score > best[0]:
                best = (score, (a, C))
    return best[1][0], best[1][1], table


# --------------------------------------------------------------------------- #
# Baselines for comparison
# --------------------------------------------------------------------------- #
def laplace_pmf(data, n, add=1.0):
    """Add-`add` (Laplace) smoothed empirical pmf over all 2**n states."""
    N = data.shape[0]
    counts = np.zeros(2 ** n)
    idx = (np.asarray(data, int) @ (1 << np.arange(n)))
    np.add.at(counts, idx, 1.0)
    return (counts + add) / (N + add * 2 ** n)


def bernoulli_pmf(data, n, alpha_smooth=1.0):
    """Independent-bit (product-of-Bernoulli) MLE with Laplace-smoothed marginals."""
    p = (data.sum(axis=0) + alpha_smooth) / (data.shape[0] + 2 * alpha_smooth)  # (n,)
    X = ru.all_states(n)
    return np.prod(np.where(X == 1, p, 1 - p), axis=1)


def bernoulli_loglik(data_eval, p_bits, per_point=False):
    """Log-likelihood of eval data under an independent-Bernoulli model.

    Returns the per-example (M,) array if ``per_point`` (for paired tests),
    else the mean.  Note: for a fully factorised model the pseudo-likelihood
    equals the likelihood, so this is directly comparable, per pixel, to
    :meth:`ParzenRBM.pseudo_loglik`.
    """
    p = np.clip(p_bits, 1e-12, 1 - 1e-12)
    X = np.asarray(data_eval, float)
    vals = X @ np.log(p) + (1 - X) @ np.log(1 - p)
    return vals if per_point else float(np.mean(vals))


# ----- conventionally trained RBMs (small n: exact marginal for scoring) --- #
def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def rbm_marginal(W, c, eta):
    """Exact visible marginal over all 2**n states of an RBM (W: n x m)."""
    X = ru.all_states(W.shape[0])
    F = X @ eta + np.logaddexp(0.0, X @ W + c).sum(axis=1)
    return np.exp(F - np.logaddexp.reduce(F))


def train_rbm_ml(data, m, l2=0.0, init=None, maxiter=1000, rng=None):
    """Exact maximum-likelihood RBM with ``m`` hidden units (small n only).

    The gradient is the exact moment gap E_data - E_Q, with E_Q enumerated over
    all 2**n visible states (hidden units summed out); optimised by L-BFGS
    (at most ``maxiter`` steps, i.e. early stopping) with an L2 penalty
    ``l2 * ||theta||^2 / 2`` on all parameters (couplings and biases; shrinking
    the biases towards 0 smooths towards the uniform pmf).  ``init`` = (W, c, eta)
    warm-starts the optimiser (e.g. from the closed form); otherwise W ~ N(0,
    0.01^2), c = 0, eta = data log-odds.  Returns (W, c, eta).
    """
    from scipy.optimize import minimize
    rng = np.random.default_rng(0) if rng is None else rng
    D = np.asarray(data, float)
    n = D.shape[1]
    X = ru.all_states(n)
    if init is None:
        p = np.clip(D.mean(0), 1e-3, 1 - 1e-3)
        init = (rng.normal(0, 0.01, (n, m)), np.zeros(m), np.log(p / (1 - p)))
    W0, c0, e0 = init
    m = W0.shape[1]

    def unpack(th):
        return th[:n * m].reshape(n, m), th[n * m:n * m + m], th[n * m + m:]

    def f(th):
        W, c, eta = unpack(th)
        Fx = X @ eta + np.logaddexp(0.0, X @ W + c).sum(axis=1)
        logZ = np.logaddexp.reduce(Fx)
        Q = np.exp(Fx - logZ)
        Hd, Hq = _sigmoid(D @ W + c), _sigmoid(X @ W + c)
        Fd = D @ eta + np.logaddexp(0.0, D @ W + c).sum(axis=1)
        nll = logZ - Fd.mean() + 0.5 * l2 * (np.sum(W * W) + c @ c + eta @ eta)
        gW = (X * Q[:, None]).T @ Hq - D.T @ Hd / len(D) + l2 * W
        gc = Q @ Hq - Hd.mean(0) + l2 * c
        ge = Q @ X - D.mean(0) + l2 * eta
        return nll, np.concatenate([gW.ravel(), gc, ge])

    th0 = np.concatenate([np.ravel(W0), c0, e0])
    res = minimize(f, th0, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "gtol": 1e-9})
    return unpack(res.x)


def train_rbm_cd(data, m, lr=0.05, epochs=(25, 50, 100, 200, 400), k=1,
                 batch=10, rng=None):
    """CD-k training (Hinton 2002): minibatch SGD, W ~ N(0, 0.01^2), c = 0,
    eta = data log-odds.  Returns a list of (W, c, eta) snapshots, one per
    entry of ``epochs`` (so early stopping can be selected on held-out data)."""
    rng = np.random.default_rng(0) if rng is None else rng
    D = np.asarray(data, float)
    N, n = D.shape
    p = np.clip(D.mean(0), 1e-3, 1 - 1e-3)
    W, c, eta = rng.normal(0, 0.01, (n, m)), np.zeros(m), np.log(p / (1 - p))
    snaps, want = [], sorted(epochs)
    for ep in range(1, want[-1] + 1):
        order = rng.permutation(N)
        for s in range(0, N, batch):
            v0 = D[order[s:s + batch]]
            h0 = _sigmoid(v0 @ W + c)
            v, h = v0, h0
            for _ in range(k):
                hs = (rng.random(h.shape) < h).astype(float)
                v = (rng.random(v0.shape) < _sigmoid(hs @ W.T + eta)).astype(float)
                h = _sigmoid(v @ W + c)
            W += lr * (v0.T @ h0 - v.T @ h) / len(v0)
            c += lr * (h0 - h).mean(0)
            eta += lr * (v0 - v).mean(0)
        if ep in want:
            snaps.append((W.copy(), c.copy(), eta.copy()))
    return snaps


# --------------------------------------------------------------------------- #
# Arbitrary-cardinality (multinoulli / Potts) visible units.
#
# The construction extends verbatim to visible units x_v in {0,...,K-1}: tie
# hidden unit i to a prototype x^(i) and use an edge potential that contributes
# 0 on a match and -alpha on a mismatch, so
#     a_i(x) = C + log p_hat_i - alpha * d(x, x^(i)),
# with d the overlap (0-1) distance d(x,x') = #{v : x_v != x'_v}.  The kernel
# becomes exp(-alpha d) on the product alphabet.  Theorem 1's proof is unchanged
# (exactly one prototype has d=0 at each point).  The binary bit-flip
# constructions of Le Roux-Bengio / Montufar-Ay have no direct K-ary analogue.
# --------------------------------------------------------------------------- #
def kary_fit(data):
    """Distinct K-ary prototypes and their counts (the histogram pass)."""
    proto, counts = np.unique(np.asarray(data, dtype=int), axis=0, return_counts=True)
    return proto, counts


def kary_kernel_weights(prototypes, counts, X, observed_mask, alpha):
    """Softmax kernel weights p_hat_i * exp(-alpha * d_obs(x, proto_i)) over i."""
    obs = np.asarray(observed_mask, bool)
    logp = np.log(counts / counts.sum())
    d = (X[:, obs][:, None, :] != prototypes[None, :, obs]).sum(axis=2)   # (M, k)
    logw = logp[None, :] - alpha * d
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw); w /= w.sum(axis=1, keepdims=True)
    return w


def kary_complete(prototypes, counts, X, observed_mask, alpha, K, ordinal=True):
    """Inpaint unobserved K-ary coordinates by the kernel-regression readout.

    The Nadaraya--Watson readout of the Parzen RBM, generalised to a K-ary
    alphabet.  For *ordinal* alphabets (e.g. quantised intensity levels) the
    coordinate is the kernel-weighted conditional expectation
    ``E[x_c | x_obs] = sum_i w_i (proto_i)_c`` rounded to the nearest level --
    the correct regression readout when levels carry an order.  For a purely
    *categorical* alphabet (``ordinal=False``) it falls back to the
    kernel-weighted majority vote.
    """
    X = np.atleast_2d(np.asarray(X, dtype=int))
    obs = np.asarray(observed_mask, bool)
    w = kary_kernel_weights(prototypes, counts, X, observed_mask, alpha)   # (M, k)
    out = X.copy()
    for c in np.where(~obs)[0]:
        if ordinal:
            out[:, c] = np.rint(w @ prototypes[:, c]).astype(int)   # E[x_c | x_obs]
        else:
            onehot = (prototypes[:, c][None, :] == np.arange(K)[:, None]).astype(float)
            out[:, c] = (w @ onehot.T).argmax(axis=1)    # (M, K) -> argmax value
    return np.clip(out, 0, K - 1)


def kary_marginal_closedform(prototypes, counts, alpha, C, K, n):
    """Exact visible marginal of the K-ary matched-filter RBM over all K**n
    states (small n only), via the free energy sum_i softplus(a_i(x))."""
    import itertools
    logp = np.log(counts / counts.sum())
    states = np.array(list(itertools.product(range(K), repeat=n)), dtype=int)
    d = (states[:, None, :] != prototypes[None, :, :]).sum(axis=2)         # (K^n, k)
    A = C + logp[None, :] - alpha * d
    F = np.logaddexp(0.0, A).sum(axis=1)
    F -= F.max(); Q = np.exp(F); Q /= Q.sum()
    return Q, states


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 6
    # ground-truth: mixture of two product distributions
    p1 = rng.uniform(0.2, 0.8, n); p2 = rng.uniform(0.2, 0.8, n)
    X = ru.all_states(n)
    Pstar = 0.5 * np.prod(np.where(X == 1, p1, 1 - p1), axis=1) \
          + 0.5 * np.prod(np.where(X == 1, p2, 1 - p2), axis=1)
    Pstar /= Pstar.sum()
    data = X[rng.choice(2 ** n, size=300, p=Pstar)]
    a, C, _ = cv_select(data, [0.5, 1, 2, 3], [2, 4, 6], metric="pll")
    model = fit(data, alpha=a, C=C)
    Q = model.marginal_exact()
    print(f"CV picked alpha={a}, C={C}")
    print(f"KL(P*||ParzenRBM) = {ru.kl_divergence(Pstar, Q):.4f}")
    print(f"KL(P*||Laplace)   = {ru.kl_divergence(Pstar, laplace_pmf(data, n)):.4f}")
    print(f"hidden units      = {model.n_hidden} (from N={len(data)} samples)")
    S = model.gibbs_sample(500, burn=100, rng=rng)
    print(f"drew {S.shape[0]} Gibbs samples, mean bit activation {S.mean():.3f} "
          f"(data {data.mean():.3f})")
