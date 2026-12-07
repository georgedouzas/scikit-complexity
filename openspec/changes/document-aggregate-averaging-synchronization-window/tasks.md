## 1. Docstring and tests

- [ ] 1.1 Rewrite the window sentences of the `AggregateAveragingSynchronizationSystem` docstring in
  `src/skcomplex/systems/physics/synchronization/_chaos.py` as in design.md: the sufficient window `(r - 1) / (2 r) <
  kappa < (r + 1) / (2 r)` with both ends, the sharp window `|1 - 2 kappa| < e^(-lambda)`, `1/4 < kappa < 3/4` at
  `r = 4`, the exact root condition of the Bernoulli shift with a delay, and the delayed logistic window set by the
  transverse Lyapunov exponent; verify the class doctest still passes
- [ ] 1.2 Add a parametrized test to `tests/systems/physics/synchronization/test_chaos.py` that runs 20 seeded random
  initial conditions in `[0.05, 0.95]` at `r = 4`, `until=2000`, for `kappa` in `0.2, 0.3, 0.7, 0.8`, and asserts that
  the last 200 differences stay below `1e-6` for all runs at `0.3` and `0.7` and for none at `0.2` and `0.8`; verify it
  passes
- [ ] 1.3 Add one sentence to `docs/examples/physics/synchronization/plot_aggregate_averaging_synchronization.py` that
  names the sufficient window `3/8 < kappa < 5/8` inside the shaded sharp window, and verify the gallery check passes
- [ ] 1.4 Commit as a conventional `docs` commit that references #137, and verify `nox -s changelog` lists it

## 2. Verification

- [ ] 2.1 Run `nox -s checks`, the tests of `tests/systems/physics/synchronization/`, and the strict docs build, and fix
  every finding
