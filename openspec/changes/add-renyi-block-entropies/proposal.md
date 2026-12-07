## Why

Issue #133: `entropy(kind='renyi')` gives the Rényi entropy of a distribution, and `entropy(kind='block')` gives
Shannon block entropies of a symbol sequence, but the two cannot be combined. There are no Rényi block entropies
`H_alpha(S_1 ... S_m)` of length-m words, and no Rényi entropy rate. These are the standard tools for the multifractal
(generalised-dimension) description of symbolic dynamics, and for estimating the topological entropy (order 0) and the
collision entropy rate (order 2) of a process.

The issue was filed against 0.9.0 with the old keyword form:

```python
import numpy as np
from skcomplex.core.analysis import entropy

x = np.random.default_rng(0).integers(0, 2, 1000)
entropy(x, kind="block", dimension=10, measure="renyi", order=2)
# AnalysisError: entropy of kind 'block' does not read measure. It reads base, dimension, variables.
```

It still reproduces on the current code, where the settings moved into `kind_params` with the refactor
`simplify-user-specs`:

```python
entropy(x, kind='block', kind_params={'dimension': 10, 'measure': 'renyi', 'order': 2})
# AnalysisError: entropy of kind 'block' does not read 'measure', 'order' in kind_params. It reads 'dimension', 'base'.
entropy(x, kind='rate', kind_params={'dimension': 10, 'measure': 'renyi', 'order': 2})
# AnalysisError: entropy of kind 'rate' does not read 'measure', 'order' in kind_params. It reads 'dimension', 'base'.
```

Expected, from the issue: `measure='renyi'` with an `order` alpha returns the Rényi entropy of the empirical
distribution of length-m words, `log(sum p_w^alpha) / (1 - alpha)`, with the Shannon limit at `alpha = 1`, and the same
option for `kind='rate'`, which returns the block differences `H_alpha(m+1) - H_alpha(m)` and their limit estimate.
Orders `0`, `2`, and `inf` (topological, collision, and min-entropy) must be accepted. For an i.i.d. fair binary
sequence every order gives a rate of `log 2`. For the golden-mean shift (no two consecutive zeros) with its
maximal-entropy measure every order gives `log((1 + sqrt 5) / 2)`. For a biased Markov chain the rates differ with the
order, which is the point of the measure: the rate is the logarithm of the largest eigenvalue of the matrix of
`P_ij^alpha`, divided by `1 - alpha`.

Use cases from the issue:

- The topological entropy (order 0) and the collision entropy rate (order 2) of a symbolic sequence, against the
  Shannon entropy rate.
- The Rényi spectrum of a Markov chain.
- Multifractal analysis of the symbolic dynamics of a chaotic map.

A prototype of the plug-in estimator on 200,000 symbols, the difference `H_alpha(m+1) - H_alpha(m)` in bits:

| process | alpha 0 | 0.5 | 1 | 2 | inf | exact |
|---|---|---|---|---|---|---|
| fair coin, m = 6 | 1.0000 | 0.9999 | 0.9998 | 0.9995 | 0.9767 | 1 for every order |
| golden mean, Parry measure, m = 6 | 0.6951 | 0.6946 | 0.6942 | 0.6940 | 0.6859 | 0.6942 for every order |
| Markov chain `P`, m = 6 | 1.0000 | 0.7923 | 0.5687 | 0.3001 | 0.1532 | 1, 0.7950, 0.5694, 0.2977, 0.1520 |

The Markov chain has `P = [[0.9, 0.1], [0.4, 0.6]]`. The tutorial exercise on Rényi block entropies works around the
gap by coding the blocks as integers with NumPy before taking the Rényi entropy.

## What Changes

- The kinds `'block'`, `'rate'`, and `'excess'` of `entropy` read two new settings, `measure`, `'shannon'` (default)
  or `'renyi'`, and `order`, the Rényi order, any number of 0 or more or `inf`, default 2 as for `'renyi'`.
- With `measure='renyi'`, `'block'` returns `H_alpha(0) ... H_alpha(m)` of the empirical law of the words of length
  `0` to `dimension`, `'rate'` returns `H_alpha(m) - H_alpha(m-1)` at `m = dimension`, the same estimate of the limit
  the Shannon rate uses, and `'excess'` returns `H_alpha(m) - m h_alpha`. Order 1 gives the Shannon values exactly.
- Square patches of a lattice, which the block kinds already read, take the Rényi measure too.
- `measure='tsallis'` is rejected for the block kinds with an `AnalysisError`, since the Tsallis entropy is not additive
  and has no rate of this form.
- Not breaking: the defaults keep every current result.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `complexity-measures`: adds the Rényi block entropies, entropy rate, and excess entropy of symbol sequences.

## Impact

- Code: `src/skcomplex/core/analysis/_entropy.py` (`KINDS`, `_compute_blocks`, `_block_entropy`, `_block_entropies`,
  `_entropy_rate`, `_excess_entropy`, the docstring of `entropy`). It reuses `_renyi`, which already handles orders 0,
  1, and `inf`.
- Tests: `tests/core/analysis/test_entropy.py`.
- Docs: the entropy section of `docs/overview/user_guide/analyse.md`.
- No new dependencies.
- Coordination: `add-program-soups` adds `entropy(kind='high-order')` in the same module, and the two touch `KINDS`.
