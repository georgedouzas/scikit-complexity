## 1. Rényi block entropies

- [x] 1.1 Add `measure` and `order` to the kinds `'block'`, `'rate'`, and `'excess'` in `KINDS` of
  `src/skcomplex/core/analysis/_entropy.py`, check `measure` against `('shannon', 'renyi')` and `order` against 0 or
  more, and verify with tests in `tests/core/analysis/test_entropy.py` that `measure='tsallis'` and `order=-1` raise
  `AnalysisError` and that the call of #133 with `kind_params={'dimension': 10, 'measure': 'renyi', 'order': 2}` runs
- [x] 1.2 Pass the measure and order from `_compute_blocks` through `_block_entropies`, `_entropy_rate`, and
  `_excess_entropy` to `_block_entropy`, which takes `_measure_of` of the word probabilities, and verify with a test
  that order 1 equals the default Shannon block entropies within 1e-12 on a random sequence and on a lattice
- [x] 1.3 Add tests of the rates of the fair coin (orders 0, 0.5, 2, `inf`), of the golden mean shift under its Parry
  measure (orders 0, 0.5, 1, 2), and of the Markov chain `[[0.9, 0.1], [0.4, 0.6]]` against
  `log2(lambda_max(P^alpha)) / (1 - alpha)` (orders 0.5, 2), each with 200,000 symbols and `dimension` 6, and verify
  they pass within the tolerances of the spec
- [x] 1.4 Add a test that the order-0 block entropy of a sequence is `log2` of the number of distinct words of every
  length, and verify it passes
- [x] 1.5 Document `measure` and `order` of the block kinds in the docstring of `entropy`, with a doctest of the
  order-2 rate of the period-two sequence `[0, 1] * 500`, which is 0, and verify the doctest runs
- [x] 1.6 Add the Rényi spectrum of a Markov chain to the entropy section of `docs/overview/user_guide/analyse.md`, the
  rate of orders 0, 1, and 2 against the eigenvalue of `P^alpha`, with the caveats on orders 0 and `inf`, and verify the
  page builds
- [x] 1.7 Commit as a conventional `feat` commit that closes #133, and verify `nox -s changelog` lists it

## 2. Verification

- [x] 2.1 Run `nox -s checks`, `nox -s tests -- tests/core/analysis/test_entropy.py`, and the strict docs build, and
  fix every finding
