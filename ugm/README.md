# ugm — a minimal undirected graphical model engine

`ugm` is a small, self-contained, pure-Python (+ NumPy/SciPy) engine for
discrete Markov random fields (MRFs). It implements **exactly** the
functionality the experiments in this paper need to build the Parzen RBM as a
bona-fide MRF and to verify the construction:

- build an overcomplete pairwise MRF from a list of cliques, per-variable
  cardinalities, and a flat weight vector (one contiguous block per clique);
- evaluate the un-normalised log-score `⟨w, φ(x)⟩` of any configuration;
- compute the **exact** log-partition `log Z` by enumeration (small models);
- draw samples with **Gibbs** sampling and **annealed** (AIS / blocked AIS)
  variants.

It is deliberately tiny: no compiled extensions, no external services, no
learning/optimisation code — just the discrete-MRF primitives used for the
paper's exactness checks and free-sampling diagnostics.

## Conventions

Clique-state indices run **first-member-fastest**: for a clique on variables
`(u₀, …, u_{d−1})` with cardinalities `(K₀, …, K_{d−1})`, the block index of a
configuration `x` is `Σⱼ x[uⱼ] · Πᵢ<ⱼ Kᵢ`. The weight vector is the
concatenation, in clique order, of the per-clique blocks (each of length
`Πⱼ Kⱼ`).

## API

```python
import numpy as np, ugm

# An RBM edge (x_v, y_h) as a 2×2 clique with W on the (1,1) entry, and a
# hidden bias b_h as a singleton clique:
cliques  = [[0, 1], [1]]
nstates  = [2, 2]
blocks   = [np.array([0., 0., 0., W]), np.array([0., b])]   # first-member-fastest

m = ugm.model(cliques, nstates, inference="exact")
ugm.weights(m)[:] = np.concatenate(blocks)      # set the flat weight vector

logZ  = ugm.infer(m, task="partition")          # exact log-partition
score = ugm.score(m, states)                    # ⟨w, φ(x)⟩ for a batch of states

# Sampling (binary models): engine ∈ {"gibbs", "ais", "ais_block"}
ugm.seed(0)
ms = ugm.model(cliques, nstates, inference="gibbs", budget=2000)
ugm.weights(ms)[:] = np.concatenate(blocks)
samples = ugm.sample(ms, 64)                    # (64, nvars) int array
```

- `ugm.model(cliques, nstates, inference="exact", budget=2000, degree=0)`
- `ugm.weights(model)` → the model's writable flat weight vector (assign via `[:]`)
- `ugm.infer(model, task="partition")` → exact `log Z` (enumeration)
- `ugm.score(model, states)` → `(M,)` array of `⟨w, φ⟩`
- `ugm.sample(model, count)` → `(count, nvars)` samples with the configured engine
- `ugm.seed(s)` → seed the sampler RNG

Exact inference (`score`, `infer`) supports variables of arbitrary
cardinality. Sampling supports binary pairwise models (all sampled models in
this paper are binary RBMs); it uses a greedy graph colouring so conditionally
independent variables update together, with SciPy sparse mat-vec for the
coupling.

## Requirements

Python ≥ 3.8, NumPy, SciPy.

## License

PolyForm Noncommercial 1.0.0 (see `LICENSE`).
