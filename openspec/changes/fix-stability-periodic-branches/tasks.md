## 1. Regression tests

- [x] 1.1 Add `test_stability_finds_both_branches_of_a_periodic_equation` to `tests/core/analysis/test_stability.py`
  for `AdlerEquationSystem(phi=0.0, detuning=0.5, epsilon=1.0)`, asserting the points `-arcsin(Δω/ε)` (`unstable node`)
  and `π + arcsin(Δω/ε)` (`stable node`, `7π/6` at these values), with and without substituted parameters, and verify
  it fails before the fix with one point
- [x] 1.2 Add `test_stability_has_no_fixed_points_outside_the_locking_range` for `detuning=2.0, epsilon=1.0`, asserting
  no fixed points, and verify it passes after the fix

## 2. Branches of periodic states

- [x] 2.1 Detect the periodic states in `_find_points` of `src/skcomplex/core/analysis/_stability.py`, from the entry's
  `period` or the shift test of the rates, and verify with a test that the Adler phase is periodic and the logistic
  population is not
- [x] 2.2 Complete the roots of periodic states with the reflections `π - s`, `-s`, `π + s`, keep the candidates where
  every rate vanishes, and report points equal modulo the period once, and verify the tests of 1.1 pass
- [x] 2.3 Run the numeric search over one period for periodic states, complementing the symbolic roots, and verify with
  a test that `x' = sin(2x)` gets four fixed points in one period, alternately stable and unstable
- [x] 2.4 State in the `kind` docstring of `stability` that the fixed points of periodic states cover one period, and
  verify the doctests of `src/skcomplex/core/analysis/_stability.py` run

## 3. Docs and checks

- [ ] 3.1 Add the periodic case, with the Adler equation, to the stability section of
  `docs/overview/user_guide/analyse.md`, and verify the strict docs build passes
- [ ] 3.2 Commit as a conventional `fix(analysis)` commit referencing #111, and verify `nox -s changelog` lists it
- [ ] 3.3 Run `nox -s formatting`, `nox -s checks`, `nox -s docs`, and the tests of the touched modules, and fix every
  finding
