"""ugm --- a minimal undirected graphical model engine.

A small, self-contained, dependency-light reimplementation of *exactly* the
discrete Markov-random-field functionality used by the experiments in this
paper:

  * build an overcomplete pairwise MRF from a list of cliques, per-variable
    cardinalities, and a flat weight vector (one contiguous block per clique);
  * evaluate the un-normalised log-score ``<w, phi(x)>`` of any configuration;
  * compute the exact log-partition ``log Z`` by enumeration (small models);
  * draw samples with Gibbs sampling and annealed (tempered) variants.

Clique-state indices run *first-member-fastest*: for a clique on variables
``(u_0, ..., u_{d-1})`` with cardinalities ``(K_0, ..., K_{d-1})`` the block
index of a configuration is ``sum_j x[u_j] * prod_{i<j} K_i``.  The weight
vector is the concatenation, in clique order, of the per-clique blocks (each of
length ``prod_j K_j``).

The public module-level functions (:func:`model`, :func:`weights`,
:func:`infer`, :func:`seed`, :func:`score`, :func:`sample`) mirror the small API
the experiment scripts rely on, so switching the experiments to this library is
a one-line import change.

Pure Python + NumPy (SciPy is used only to accelerate sampling of large sparse
models).  No compiled extensions, no external services.

License: PolyForm Noncommercial 1.0.0.
"""

import numpy as np

__all__ = ["Model", "model", "weights", "infer", "seed", "score", "sample"]

# Module-global RNG so that ugm.seed(s) makes sampling reproducible.
_RNG = np.random.default_rng(0)


def seed(s):
    """Seed the sampler RNG (mirrors the native library's ``seed``)."""
    global _RNG
    _RNG = np.random.default_rng(int(s))


def _sigmoid(z):
    # branch-free of overflow: evaluate each half on its own domain
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class Model:
    """An overcomplete pairwise (or higher-order) discrete MRF.

    Parameters
    ----------
    cliques : list of list of int
        Each clique is a list of variable indices.
    nstates : sequence of int
        Cardinality of every variable.
    inference : str
        Sampling engine used by :meth:`sample`: ``"exact"`` (no sampling; use
        :meth:`log_partition`), ``"gibbs"``, ``"ais"`` or ``"ais_block"``.
    budget : int
        Sampling budget (number of Gibbs sweeps; for annealed engines, the
        total number of sweeps spread across the temperature ladder).
    degree : int
        Number of intermediate temperatures for the annealed engines.
    """

    def __init__(self, cliques, nstates, inference="exact", budget=2000,
                 degree=0):
        self.cliques = [list(map(int, c)) for c in cliques]
        self.nstates = np.asarray(nstates, dtype=np.int64).ravel()
        self.nvars = int(self.nstates.size)
        self.inference = str(inference)
        self.budget = int(budget)
        self.degree = int(degree)

        # per-clique block sizes, weight offsets, and first-member-fastest strides
        self.block_sizes, self.strides = [], []
        for c in self.cliques:
            card = self.nstates[c]
            self.block_sizes.append(int(np.prod(card)) if len(c) else 1)
            st = np.ones(len(c), dtype=np.int64)
            for j in range(1, len(c)):
                st[j] = st[j - 1] * card[j - 1]
            self.strides.append(st)
        self.offsets = np.concatenate([[0], np.cumsum(self.block_sizes)]).astype(np.int64)
        self.nweights = int(self.offsets[-1])
        self.weights = np.zeros(self.nweights, dtype=float)

        self._sampler = None   # built lazily on first sample()

    # ---- scoring / exact inference ------------------------------------- #
    def _clique_index(self, states, ci):
        c = self.cliques[ci]
        if not c:
            return np.zeros(len(states), dtype=np.int64)
        return (states[:, c] * self.strides[ci][None, :]).sum(axis=1)

    def score(self, states):
        """Un-normalised log-scores ``<w, phi(x)>`` for a batch of configs."""
        states = np.atleast_2d(np.asarray(states, dtype=np.int64))
        out = np.zeros(len(states), dtype=float)
        for ci in range(len(self.cliques)):
            out += self.weights[self.offsets[ci] + self._clique_index(states, ci)]
        return out

    def _all_states(self):
        """Enumerate every joint configuration (mixed-radix), shape (prod K, nvars)."""
        total = int(np.prod(self.nstates))
        cols = []
        rep = 1
        for i in range(self.nvars):
            k = int(self.nstates[i])
            col = np.repeat(np.tile(np.arange(k), rep), total // (rep * k))
            cols.append(col)
            rep *= k
        return np.stack(cols, axis=1).astype(np.int64)

    def log_partition(self):
        """Exact ``log Z = log sum_x exp(score(x))`` by enumeration."""
        sc = self.score(self._all_states())
        m = sc.max()
        return float(m + np.log(np.exp(sc - m).sum()))

    # ---- sampling ------------------------------------------------------- #
    def _build_binary_sampler(self):
        """Precompute an effective bias vector and coupling matrix for Gibbs.

        Valid for binary variables (all our sampled models are binary RBMs).
        For a unary clique on ``i`` with block ``[t0, t1]`` the log-odds bias is
        ``t1 - t0``.  For a pairwise clique on ``(i, j)`` with block indexed by
        ``x_i + 2 x_j`` the log-odds of ``x_i`` given ``x_j`` is affine in
        ``x_j``; its slope goes into a coupling matrix ``A`` and its intercept
        folds into the bias (symmetrically for ``x_j``).  A greedy graph
        colouring lets conditionally independent variables update together.
        """
        from scipy import sparse
        if np.any(self.nstates != 2):
            raise ValueError("ugm sampling supports binary variables only.")
        nv = self.nvars
        bias = np.zeros(nv)
        rows, cols, vals = [], [], []
        adj = [set() for _ in range(nv)]
        for ci, c in enumerate(self.cliques):
            blk = self.weights[self.offsets[ci]:self.offsets[ci] + self.block_sizes[ci]]
            if len(c) == 1:
                bias[c[0]] += blk[1] - blk[0]                 # t1 - t0
            elif len(c) == 2:
                i, j = c
                t00, t10, t01, t11 = blk[0], blk[1], blk[2], blk[3]
                # log-odds of x_i given x_j = 0 / 1  (index = x_i + 2 x_j)
                li0, li1 = (t10 - t00), (t11 - t01)
                bias[i] += li0;  A_ij = li1 - li0            # slope on x_j
                lj0, lj1 = (t01 - t00), (t11 - t10)
                bias[j] += lj0;  A_ji = lj1 - lj0            # slope on x_i
                rows += [i, j]; cols += [j, i]; vals += [A_ij, A_ji]
                adj[i].add(j); adj[j].add(i)
            elif len(c) > 2:
                raise ValueError("ugm sampling supports pairwise models only.")
        A = sparse.csr_matrix((vals, (rows, cols)), shape=(nv, nv))
        # greedy colouring so each colour class is conditionally independent
        colour = -np.ones(nv, dtype=int)
        for v in range(nv):
            used = {colour[u] for u in adj[v] if colour[u] >= 0}
            k = 0
            while k in used:
                k += 1
            colour[v] = k
        classes = [np.where(colour == k)[0] for k in range(colour.max() + 1)]
        self._sampler = dict(A=A, bias=bias, classes=classes)
        return self._sampler

    def _gibbs_sweeps(self, X, nsweeps, beta=1.0):
        """In-place blocked (coloured) Gibbs sweeps on X (nvars, nchains)."""
        s = self._sampler
        A, bias, classes = s["A"], s["bias"], s["classes"]
        for _ in range(nsweeps):
            for S in classes:
                logits = beta * (bias[S][:, None] + A[S, :] @ X)
                p = _sigmoid(logits)
                X[S, :] = (_RNG.random(p.shape) < p).astype(X.dtype)
        return X

    def sample(self, count):
        """Draw ``count`` samples using the model's configured engine.

        Returns an ``(count, nvars)`` integer array.
        """
        if self._sampler is None:
            self._build_binary_sampler()
        nv = self.nvars
        X = (_RNG.random((nv, count)) < 0.5).astype(np.int8)
        if self.inference == "gibbs":
            self._gibbs_sweeps(X, max(1, self.budget))
        elif self.inference in ("ais", "ais_block"):
            # annealed / tempered transitions: warm up from the uniform base
            # (beta=0) to the target (beta=1) along a temperature ladder, then
            # decorrelate at beta=1.  On a diffuse target every schedule lands
            # at the same near-uniform statistics.
            ntemp = max(1, self.degree)
            per = max(1, self.budget // (ntemp + 1))
            for t in range(1, ntemp + 1):
                self._gibbs_sweeps(X, per, beta=t / ntemp)
            self._gibbs_sweeps(X, per, beta=1.0)
        else:
            raise ValueError(f"unknown sampling engine {self.inference!r}; "
                             "use 'gibbs', 'ais', or 'ais_block'.")
        return X.T.astype(np.int64)


# --------------------------------------------------------------------------- #
# Module-level API mirroring the small native interface the experiments use.
# --------------------------------------------------------------------------- #
def model(cliques, nstates, inference="exact", budget=2000, degree=0):
    """Construct a :class:`Model` (mirrors ``native.model``)."""
    return Model(cliques, nstates, inference=inference, budget=budget,
                 degree=degree)


def weights(m):
    """Return the model's writable flat weight vector (assign via ``[:]``)."""
    return m.weights


def infer(m, task="partition"):
    """Exact inference.  Only ``task="partition"`` (returns ``log Z``)."""
    if task != "partition":
        raise ValueError(f"ugm.infer only supports task='partition', got {task!r}.")
    return m.log_partition()


def score(m, states):
    """Un-normalised log-scores of a batch of configurations."""
    return m.score(states)


def sample(m, count):
    """Draw ``count`` samples from ``m`` using its configured engine."""
    return m.sample(count)
