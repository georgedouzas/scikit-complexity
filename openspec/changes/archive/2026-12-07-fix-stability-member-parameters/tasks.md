## 1. Regression tests

- [x] 1.1 Add `test_stability_differentiates_the_lotka_volterra_interaction` to `tests/core/analysis/test_stability.py`
  for one species, `b = [1.0]`, `a = [[-0.5]]`, asserting the Jacobian `b + 2 a x`, the fixed points 0 and 2, and the
  eigenvalue -1 with `stable node` at 2, and verify it passes on the current code (the part of #131 already fixed)
- [x] 1.2 Add `test_stability_keeps_per_member_interaction_parameters` for `b = [1.0, 2.0]`, `a = [[-1, 0], [0, -1]]`,
  asserting the fixed points `(0, 0)`, `(0, 2)`, `(1, 0)`, `(1, 2)` and the eigenvalues -1 and -2 at `(1, 2)`, and for
  `a = [[-1, -0.5], [-0.5, -1]]` the eigenvalues 0 and -2 at `(0, 2)`, compared with `diag(b + A x) + diag(x) A` from
  NumPy, and verify it fails before the fix

## 2. Per-member parameters of interactions

- [x] 2.1 Build the member entries of a group in `_Dynamics._expand_groups` of
  `src/skcomplex/core/analysis/_stability.py` from the group's element and the interactions bound to the group, in
  place of the owner path, and verify the tests of 1.2 pass
- [x] 2.2 Leave the generic symbols of per-member entries out of the parameter values of `_get_dynamics_of`, raise
  `AnalysisError` when one remains in an expanded equation, and verify with a test on the tipping cascade that every
  node reads its own control `c`
- [x] 2.3 Run `tests/core/analysis/` and the doctests of `src/skcomplex/core/analysis/`, and update every expected
  output that printed a collapsed generic parameter symbol

## 3. Docs and checks

- [x] 3.1 Check the stability section of `docs/overview/user_guide/analyse.md` for group examples, and verify the strict
  docs build passes
- [x] 3.2 Commit as a conventional `fix(analysis)` commit referencing #131, and verify `nox -s changelog` lists it
- [x] 3.3 Run `nox -s formatting`, `nox -s checks`, `nox -s docs`, and the tests of the touched modules, and fix every
  finding
