# Tasks

## 1. Kinds of surrogate

- [ ] 1.1 Add `KINDS` and the parameters `kind='shuffle'` and `kind_params=None` to `surrogate_test` in
  `src/skcomplex/core/analysis/_surrogates.py`, checked with `_get_kind_params`, and move the shuffle into `_shuffle`,
  and verify with `test_surrogate_test_unknown_kind` and `test_surrogate_test_shuffle_unchanged` in
  `tests/core/analysis/test_surrogates.py` that an unknown kind raises `AnalysisError` and the existing doctest still
  gives 0.05
- [ ] 1.2 Add `_randomize_phases` for `'fourier'` with the setting `joint`, and verify with
  `test_surrogate_test_fourier_keeps_spectrum` and `test_surrogate_test_fourier_joint_keeps_cross_correlation` the
  scenarios Spectrum kept and Cross-correlation kept or broken
- [ ] 1.3 Add `_adjust_amplitudes` for `'aaft'` and `_iterate_amplitudes` for `'iaaft'` with `n_iterations`, and
  verify with `test_surrogate_test_amplitude_kinds_keep_values` the scenario Values kept, and with
  `test_surrogate_test_iaaft_rejects_logistic_map` and `test_surrogate_test_iaaft_keeps_linear_process` the logistic
  map and AR(1) scenarios
- [ ] 1.4 Raise `AnalysisError` for `n_iterations` below 1 and for a setting of another kind, such as `joint` with
  `'shuffle'`, and verify both with tests
- [ ] 1.5 Rewrite the docstrings of `surrogate_test` and `SurrogateTestResult` to describe every kind, the properties
  its surrogates keep, and the assumption of stationarity, with a doctest of a Fourier test, and verify the doctests
  run with `pytest --doctest-modules src/skcomplex/core/analysis/_surrogates.py`

## 2. Documentation

- [ ] 2.1 Extend the `surrogate_test` paragraph of `docs/overview/user_guide/analyse.md` with the four kinds and a
  runnable IAAFT test of nonlinearity on the logistic map, replacing the hand-written phase randomisation the issue
  names, and verify the page runs under `pytest-markdown-docs`
- [ ] 2.2 Commit the change as a conventional `feat(analysis)` commit referencing #124, and verify `nox -s changelog`
  lists it

## 3. Verification

- [ ] 3.1 Run `nox -s formatting`, `nox -s checks`, `nox -s docs`, and the tests of `tests/core/analysis/`, and fix
  every finding
