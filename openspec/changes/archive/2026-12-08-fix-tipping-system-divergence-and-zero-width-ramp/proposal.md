## Why

Two tipping systems of `physics/climate` fail on valid inputs (#123).

1. `simulate(SuteraFraedrichTippingSystem('bifurcation'), until=800, dt=2)` gives `earth.T = NaN` after tipping. The
   `'noise'` case with `until=3000` also gives NaN. `'rate'` with `rho=0.25` ends at `-293.56 K`, which is not
   physical. The issue names two likely causes: the default solver step is too large for the cold branch, or the
   albedo function is unbounded.
2. `RampedStochasticFoldSystem(phi0=0.2, phi1=0.2)` raises `ZeroDivisionError` because the ramp has zero width. The
   expected result is a constant control. The Tipping points chapter works around it with `phi1 = phi0 + 1e-9`.

Both still reproduce on the current code, with the API of `simulate` on the prepared system:

- `SuteraFraedrichTippingSystem(tipping='bifurcation', until=800, dt=2)`: NaN, minimum `-399.04` before it, with
  overflow warnings from the compiled drift.
- `tipping='noise'`, `until=3000`, `random_state=0`: NaN, minimum `-1559.09` before it.
- `tipping='rate'`, `rho=0.25`, `until=300`: ends at `-293.56`. `rho=0.1` stays warm and ends at `303.22`.
- The same bifurcation run with a solver step ten times smaller, `SDESolver(dt=0.005)`, also goes negative near
  `mu = 0.718` and then NaN, so the solver step is not the cause.
- `RampedStochasticFoldSystem(phi0=0.2, phi1=0.2).prepare()` raises `ZeroDivisionError: symbolic division by zero`.

The cause of the first failure is the unbounded albedo. The model `dT = c0 [-T^4 + c1 mu (b2 T^2 - a2)] dt` takes the
coalbedo `b2 T^2 - a2` linear in `T^2` at every temperature, so it turns negative below `sqrt(a2 / b2)`. The quartic
then has only the roots `+-T_+` (warm, stable) and `+-T_-` (unstable), and the "other stable root of the quartic" that
the docstring says a tipped state falls to is `-T_-`, a negative temperature: `-293.59 K` at the end of the rate ramp,
which the rate run reaches. Past the fold no real root is left, so the state falls to `-infinity` in finite time and
overflows to NaN; with noise it crosses `-T_+` and does the same. The existing test even asserts `fast[-1] < 0`, and
the gallery example stops the bifurcation run at 720 years, before the blow-up. The model has no physical cold state.

The cause of the second failure is `ramp(t, start, end, height)` of `core.components.laws.utils`, which divides by
`end - start`, and `RampedFoldInteraction` sets `end = (phi1 - phi0) / rate`, which is 0 for `phi1 = phi0`.
`LeadingFollowingCascadeSystem`, built on the same interaction, fails the same way.

## What Changes

- `SuteraFraedrichTippingSystem` and `StochasticEnergyBalanceInteraction` bound the coalbedo from below by an
  ice-covered floor `ice_coalbedo`, so absorbed radiation is `c1 mu max(b2 T^2 - a2, ice_coalbedo)`. The floor lies
  below the coalbedo at the unstable equilibrium, so the warm and unstable equilibria, the fold near `mu = 0.76`, and
  the critical rate near `0.175` stay those of Fang et al., and a tipped state settles at the cold equilibrium
  `T_c = (c1 mu ice_coalbedo)^(1/4)`. `StochasticEnergyBalanceInteraction`, which holds the model parameters, gains
  the parameter `ice_coalbedo`, and the system takes `ice_coalbedo`, `None` for the value of the type, and passes it
  on, as it does `nu`.
- The docstring says a tipped state falls to the cold equilibrium of the ice-covered planet, not to "the other stable
  root of the quartic".
- `ramp` with `end == start` is a step to `height` at `start`, so a zero-width ramp is a constant after the start.
  `RampedStochasticFoldSystem(phi0=0.2, phi1=0.2)` has the constant control `0.2`.
- `rate` of `RampedFoldInteraction` and of the systems on it must be positive, so `rate = 0` raises a
  `ValidationError` that asks for a positive rate rather than a `ZeroDivisionError`.
- **BREAKING** (results only): rate-, noise-, and bifurcation-tipped runs of `SuteraFraedrichTippingSystem` end near
  `T_c` (about 250 K for the noise and rate types, 135 K for the bifurcation type at `mu = 0.68`) instead of a negative
  temperature or NaN.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: the surveyed earth systems requirement gains scenarios for a bounded tipped state of the
  Sutera-Fraedrich system and for a zero-width ramp of the ramped fold.
- `hybrid-dynamics`: the drivers requirement states that a ramp of zero width is a step.

## Impact

- Code: `src/skcomplex/systems/physics/climate/_tipping_types.py` (`TIPPING_TYPES`,
  `StochasticEnergyBalanceInteraction`, `SuteraFraedrichTippingSystem`, `RampedFoldInteraction`),
  `src/skcomplex/core/components/laws/utils/_signals.py` (`ramp`).
- Tests: `tests/systems/physics/climate/test_tipping_types.py`, the tests of `_signals.py` under
  `tests/core/components/laws/`.
- Docs: `docs/examples/physics/climate/plot_sutera_fraedrich_tipping.py`. The Tipping points chapter that uses
  `phi1 = phi0 + 1e-9` lives in the separate tutorials repository, which can drop the workaround once this is released.
- No new dependencies.
