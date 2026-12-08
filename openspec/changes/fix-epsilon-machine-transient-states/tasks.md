## 1. Regression test

- [x] 1.1 Add a test of the even process to `tests/core/analysis/test_computational_mechanics.py`, a helper that
  draws 50,000 symbols of `HiddenMarkovSourceSystem` with the matrices of #119 and `random_state=1894`, asserting two
  states, `statistical_complexity` within 0.01 of 0.918, and `entropy_rate` within 0.01 of 2/3 for every
  `max_length` from 2 to 6, and verify it fails on the current code with 3 to 7 states

## 2. Synchronizing histories

- [x] 2.1 Count the histories up to `max_length + 1` in `epsilon_machine` of
  `src/skcomplex/core/analysis/_computational_mechanics.py`, raise `AnalysisError` unless `max_length + 1` is shorter
  than the series, and verify `test_epsilon_machine_rejects_long_histories` with the new bound in its message
- [x] 2.2 Add a private test of synchronization that checks every older extension of a longest history against the
  pooled law of its state, drop the histories that fail and the states left empty, keep the states of `_homogenize`
  when none synchronizes, and verify with a test that `0^L` of the even process is dropped and every other history kept
- [x] 2.3 Make `_successors` follow the longer word `(*h, s)` when the suffix does not synchronize, tested against the
  kept states, and verify with a test that `100` and `001` of the even process reach the same state on a 0
- [x] 2.4 Compute `stationary` as the stationary law of the reconstructed chain, and verify that the even-process test
  of 1.1 passes and that the golden mean, fair coin, and period-three tests pass unchanged
- [x] 2.5 Add a test that the Markov source of `plot_markov_source.py` keeps two states with visits within 0.01 of 0.8
  and 0.2, and verify it passes
- [x] 2.6 Update the docstrings of `epsilon_machine` and `EpsilonMachineResult` (the synchronization test, the
  stationary law, the new bound), keep the doctest of `[0, 0, 1] * 300` at `(3, 1.585, 0.0)`, and verify the doctests
  run
- [x] 2.7 Add the even process to the epsilon-machine paragraph of `docs/overview/user_guide/analyse.md`, two states
  and 0.918 bits, and verify the page builds
- [ ] 2.8 Commit as a conventional `fix` commit that closes #119, and verify `nox -s changelog` lists it

## 3. Verification

- [ ] 3.1 Run `nox -s checks`, the tests of `tests/core/analysis/test_computational_mechanics.py`, the gallery example
  `plot_markov_source.py`, and the strict docs build, and fix every finding
