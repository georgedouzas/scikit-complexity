## 1. Derivatives of reductions

- [ ] 1.1 Add the `_derivative_` hook of `_ReductionFunction` for `total`, `mean`, and `variance` in
  `src/skcomplex/components/laws/utils/_reductions.py`, with the error for the values of the reduced member, and
  verify the mean-distance scenario on the NumPy backend in `tests/components/laws/utils/test_reductions.py`
- [ ] 1.2 Verify the mean-distance scenario on the Numba and JAX backends in the same test module
- [ ] 1.3 Raise `ValidationError` for derivatives of the other reductions, and verify the scenario in the same test
  module
- [ ] 1.4 Verify the gradient-flow scenario with `GradientInteraction` in
  a check of the gallery script of 2.1, since `GradientInteraction` lives in `shared.general.gradients`
- [ ] 1.5 Document derivatives of reductions in the user guide on writing laws with a runnable example, and verify the
  markdown tests run it

## 2. Active-inference flock

- [ ] 2.1 Add `FreeEnergyInteraction` and `ActiveInferenceFlockSystem` in
  `docs/examples/biology/collective_behaviour/plot_active_inference_flock.py`, and verify the
  one-sector, set-point, and defaults scenarios in the Checks cell of
  `docs/examples/biology/collective_behaviour/plot_active_inference_flock.py`
- [ ] 2.2 Add the observables and the milling configuration, and verify the collective-states scenario in the same
  Checks cell
- [ ] 2.3 Add the gallery example `docs/examples/biology/collective_behaviour/plot_active_inference_flock.py` with the
  polarized and milling configurations and the polarization over a sweep of `Gamma_z`, and verify the strict gallery
  build runs it

## 3. Integration

- [ ] 3.1 Commit the work as conventional `feat` commits and verify `nox -s changelog` lists them
- [ ] 3.2 Run `nox` formatting, checks, tests of the touched modules, and the strict docs build, and fix every finding
