## 1. Zero-width ramp

- [x] 1.1 Make `ramp` in `src/skcomplex/core/components/laws/utils/_signals.py` return `step(t, start, height)` when
  `start` and `end` are numbers with `end == start`, and state it in its docstring; verify with tests in
  `tests/core/components/laws/utils/test_signals.py` that `ramp(t, 2, 2, 5)` is `0` at `t = 1` and `5` at `t = 2` and
  `3`, and that a ramp with a symbolic end still compiles
- [x] 1.2 Annotate `rate` of `RampedFoldInteraction` in `src/skcomplex/systems/physics/climate/_tipping_types.py` as
  positive, and verify with a test that `RampedStochasticFoldSystem(rate=0).prepare()` raises `ValidationError`
- [x] 1.3 Add a test to `tests/systems/physics/climate/test_tipping_types.py` that
  `RampedStochasticFoldSystem(phi0=0.2, phi1=0.2, sigma=0, until=50)` prepares and stays at its lower branch at
  `phi = 0.2` within 1e-6, and that `LeadingFollowingCascadeSystem` with `phi0 == phi1` prepares; verify both pass

## 2. Bounded energy balance

- [x] 2.1 Add the declared parameter `ice_coalbedo` to `StochasticEnergyBalanceInteraction`, nonnegative with default
  `0.0`, and write the absorbed radiation as `c1 mu max(b2 T^2 - a2, ice_coalbedo)` in its `_prepare`, with the
  docstring stating the floor as the coalbedo of an ice-covered planet; verify the interaction doctest passes
- [x] 2.2 Add `'ice_coalbedo'` to `TIPPING_TYPES`, `0.05` for `'bifurcation'` and `0.4` for `'noise'` and `'rate'`, and
  the parameter `ice_coalbedo=None` to `SuteraFraedrichTippingSystem`, passed to the interaction like `nu`; verify
  with tests that the warm start stays `291.6` for `'rate'` and the scenarios Value of the type and Given floor
- [x] 2.3 Rewrite the tipping sentence of the `SuteraFraedrichTippingSystem` docstring: a tipped state falls to the cold
  equilibrium `T_c = (c1 mu ice_coalbedo)^(1/4)` of the ice-covered planet, the floor leaves the warm and unstable
  equilibria unchanged, and the model holds for `mu > 0`; verify the doctest passes
- [x] 2.4 Add tests that the bifurcation run until 800 with `dt=2`, the noise run until 3000 with `random_state=0`, and
  the rate run with `rho=0.25` until 300 have finite temperatures above 100 K throughout, and that the rate and noise
  runs end within 5 K of `249.7` and the bifurcation run within 5 K of `(c1 mu ice_coalbedo)^(1/4)` at its final `mu`;
  verify they pass
- [x] 2.5 Change `test_sutera_fraedrich_tipping_has_a_critical_rate` to assert that the fast ramp at `rho = 0.2` ends
  below 260 K and above 240 K instead of below 0, and keep the slow-ramp assertions; verify the test passes
- [x] 2.6 Extend `docs/examples/physics/climate/plot_sutera_fraedrich_tipping.py` to run the bifurcation type until
  800, show the fall to the cold equilibrium, and name the ice floor in its text; verify the gallery check passes
- [ ] 2.7 Commit the ramp fix and the bounded balance as conventional `fix` commits that reference #123, and verify
  `nox -s changelog` lists them

## 3. Verification

- [ ] 3.1 Run `nox -s checks`, the tests of `tests/systems/physics/climate/` and `tests/core/components/laws/utils/`,
  and the strict docs build, and fix every finding

## Workflow follow-up

- Drop the `phi1 = phi0 + 1e-9` workaround from the Tipping points chapter of the tutorials repository after release.
