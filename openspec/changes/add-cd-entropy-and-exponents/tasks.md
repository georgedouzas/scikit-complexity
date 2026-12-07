## 1. The (c, d)-entropy

- [ ] 1.1 Add the kind `'cd'` with `c`, `d`, and `probabilities` to `KINDS` of `src/skcomplex/core/analysis/_entropy.py`
  and a private `_cd_entropy` that computes eq. 6.59 with `scipy.special.gamma` and `gammaincc`, dispatched from
  `_compute_distribution`, and verify with tests in `tests/core/analysis/test_entropy.py` that `(1, 1)` of
  `[0.5, 0.25, 0.125, 0.125]` gives `1 + (7/4) ln 2` and `(0.5, 0)` gives `(S_q + 1) / q` within 1e-9
- [ ] 1.2 Raise `AnalysisError` unless `0 < c <= 1`, `d > -1`, and `1 - c + c d > 0`, with the range in the message,
  and verify with tests that `c = 1.5`, `c = 0`, and `d = -2` raise it
- [ ] 1.3 Add a test that the `(c, d)`-entropy of samples equals that of their empirical probabilities, and verify it
  passes
- [ ] 1.4 Document the kind in the docstring of `entropy`, with the misprint of eq. 6.57 and the constants of eqs. 6.61
  and 6.62, and a doctest of the `(1, 1)` value, and verify the doctest runs

## 2. Exponents of the entropy class

- [ ] 2.1 Add the kind `'entropy-class'` with `sizes` and `fit_sizes` to `KINDS` of
  `src/skcomplex/core/analysis/_scaling.py`, which fits `W / (N W')` against `1 / ln W` by least squares and returns
  `(c, d)` per series in `exponent`, the sizes in `scales`, and the ratios in a new `ScalingResult` field `ratios`, and
  verify with tests in `tests/core/analysis/test_scaling.py` the exponential, algebraic, and stretched exponential
  scenarios
- [ ] 2.2 Add a test of the ageing walk of Thurner with `beta = 0.5`, counting its decisions up to `10^7` in the test,
  with `fit_sizes=(1e5, None)`, and verify it gives `c = 1` within 0.01 and `d = 2` within 0.05
- [ ] 2.3 Raise `AnalysisError` for fewer than three sizes, sizes that do not grow, or a missing `sizes`, and verify
  each with a test
- [ ] 2.4 Document the kind and the field `ratios` in the docstrings of `scaling` and `ScalingResult`, with a doctest
  of `ln W = N ln 2`, and verify the doctest runs

## 3. Guide and commit

- [ ] 3.1 Add the `(c, d)`-entropy and the estimate of the class of a growing phase space to the entropy section of
  `docs/overview/user_guide/analyse.md`, with the three growth laws and the plot of `ratios` against `1 / ln W`, and
  verify the page builds
- [ ] 3.2 Commit as conventional `feat` commits that close #118, and verify `nox -s changelog` lists them

## 4. Verification

- [ ] 4.1 Run `nox -s checks`, the tests of `tests/core/analysis/test_entropy.py` and `test_scaling.py`, and the strict
  docs build, and fix every finding
