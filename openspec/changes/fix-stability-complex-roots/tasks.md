## 1. Regression tests

- [x] 1.1 Add `test_stability_drops_complex_roots` to `tests/core/analysis/test_stability.py` for
  `CuspFormSystem(beta1=0.5)` (one point, `stable node`) and `CuspFormSystem(beta1=0.0, beta2=-1.0)` (the point 0,
  `stable node`), and verify it fails before the fix with three points
- [x] 1.2 Add `test_stability_keeps_real_roots_written_with_complex_numbers` for `CuspFormSystem(beta1=0.1, beta2=1.0)`,
  asserting three points classified `stable node`, `unstable node`, `stable node`, and verify it passes before and
  after the fix

## 2. Real fixed points

- [x] 2.1 Keep only the points of `_find_points` in `src/skcomplex/core/analysis/_stability.py` whose components are
  real within `ZERO` relative to their size at the parameter values, keeping points that stay symbolic, and verify the
  tests of 1.1 and 1.2 pass
- [x] 2.2 Run the numeric search when every symbolic root is dropped, and verify with a test that a system whose
  symbolic roots are all complex returns no fixed points rather than complex ones
- [x] 2.3 State in the `kind` docstring of `stability` that the fixed points found are those real at the parameter
  values, and verify the doctests of `src/skcomplex/core/analysis/_stability.py` run

## 3. Docs and checks

- [ ] 3.1 State in the stability section of `docs/overview/user_guide/analyse.md` that only real fixed points are
  returned, and verify the strict docs build passes
- [ ] 3.2 Commit as a conventional `fix(analysis)` commit referencing #122, and verify `nox -s changelog` lists it
- [ ] 3.3 Run `nox -s formatting`, `nox -s checks`, `nox -s docs`, and the tests of the touched modules, and fix every
  finding
