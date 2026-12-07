## Why

Issue #118: `entropy(p, kind='cd', probabilities=True)` raises `AnalysisError`. The available kinds are shannon, renyi,
tsallis, block, rate, excess, lempel-ziv, permutation, sample, approximate, multiscale, spectral, and ensemble. The
issue asks for:

- `kind='cd'` with the parameters `c` and `d`, the generalised entropy of Hanel and Thurner (Thurner et al. 2018,
  eq. 6.59, via the incomplete gamma function);
- a helper that estimates `(c, d)` from how the phase-space volume `W(N)` grows with the size `N` (eqs. 6.77-6.78).

The Information chapter of the complexity-science tutorials computes `S_{c,d}` with `scipy.special.gammaincc` by hand,
as `e r / c * sum(gamma(1 + d) * gammaincc(1 + d, 1 - c ln p_i)) - r` with `r = 1 / (1 - c + c d)`, and estimates
`(c, d)` with NumPy finite differences, for want of both in the package.

It still reproduces on the current code, with the settings in `kind_params` since the refactor `simplify-user-specs`:

```python
from skcomplex.core.analysis import entropy

entropy([0.5, 0.25, 0.25], kind='cd', kind_params={'probabilities': True, 'c': 0.5, 'd': 1})
# AnalysisError: entropy has kind='cd'. Use one of shannon, renyi, tsallis, block, rate, excess, lempel-ziv,
# permutation, sample, approximate, multiscale, spectral, ensemble.
```

The `(c, d)`-entropy is the entropy class of a system whose phase space grows sub- or super-exponentially, such as the
ageing random walk and the sample-space-reducing processes, and Shannon (`(1, 1)`) and Tsallis (`(q, 0)`) are its
special cases. The exponents are read from `W(N)`: `c = 1 - lim 1 / (N W' / W)` and
`d = lim ln W (W / (N W') + c - 1)`, which give `(1, 1)` for `W = 2^N`, `(1 - 1/b, 0)` for `W = N^b`, and
`(1, 1/gamma)` for `W = exp(lambda N^gamma)`.

## What Changes

- New kind `'cd'` of `entropy`, with the settings `c` (default 1), `d` (default 1), and `probabilities`, giving
  `S_{c,d}(p) = (e r / c) sum_i Gamma(1 + d, 1 - c ln p_i) - r` with `r = 1 / (1 - c + c d)`, in nats, Thurner's eq.
  6.59. It equals `1 + H` in nats at `(1, 1)` and `(S_q + 1) / q` at `(q, 0)`, Thurner's eqs. 6.61 and 6.62.
- New kind `'entropy-class'` of `scaling`, which reads series of `ln W(N)`, one row per size `N` and one column per
  system, with the sizes as the setting `sizes`. Eqs. 6.77-6.78 say that the ratio `W / (N W')` tends to
  `(1 - c) + d / ln W`, so the kind fits that line over the sizes of `fit_sizes` and returns `(c, d)`, with the ratio
  at every size. Plugging the finite-size `c(N)` into eq. 6.78 instead gives `d = 0` at every size for every `W`, which
  is why the estimate is a fit and not the formulas read at the largest size.
- Not breaking.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `complexity-measures`: adds the `(c, d)`-entropy of distributions and the estimate of the scaling exponents of the
  phase space.

## Impact

- Code: `src/skcomplex/core/analysis/_entropy.py` (`KINDS`, `_compute_distribution`, a private `_cd_entropy`, the
  docstring of `entropy`) and `src/skcomplex/core/analysis/_scaling.py` (`KINDS`, the new kind, `ScalingResult`
  fields).
- Tests: `tests/core/analysis/test_entropy.py` and `tests/core/analysis/test_scaling.py`.
- Docs: the entropy section of `docs/overview/user_guide/analyse.md`.
- No new dependencies. SciPy gives `special.gammaincc` and `special.gamma`.
- Coordination: `add-renyi-block-entropies` and `add-program-soups` touch `KINDS` of `_entropy.py`.
