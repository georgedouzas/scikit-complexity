## Context

`_tipping_types.py` of `src/skcomplex/systems/physics/climate` holds the two systems.
`StochasticEnergyBalanceInteraction` writes `dT = c0 [-T^4 + c1 mu (b2 T^2 - a2)] dt + sqrt(nu) dW` with `dmu = -drift
dt` and a logistic ramp `lam` of `b2` and `a2`. `SuteraFraedrichTippingSystem` reads the per-type constants of
`TIPPING_TYPES` and starts at the warm root, with the default solver `SDESolver(dt=0.05)`. `RampedFoldInteraction` sets
the control `phi0 + ramp(t, 0, (phi1 - phi0) / rate, phi1 - phi0)`, and `ramp` of
`core/components/laws/utils/_signals.py` returns `where(t < start, 0, where(t < end, height (t - start) / (end - start),
height))`. See proposal.md - Why for the reproduction and the root causes.

The roots of the quartic, from `T^2 = (c1 mu b2 +- sqrt((c1 mu b2)^2 - 4 c1 mu a2)) / 2` at `mu = 1`, and the
coalbedo `b2 T_-^2 - a2` at the unstable root:

| type | `T_+` | `T_-` | coalbedo at `T_-` |
| --- | --- | --- | --- |
| bifurcation | 274.19 K | 160.75 K | 0.0687 |
| noise, and rate at the start | 291.56 K | 281.34 K | 0.645 |
| rate at the end of the ramp | 303.40 K | 293.59 K | 0.765 |

## Goals / Non-Goals

**Goals:**
- Bounded, positive temperatures for every type, every seed, and every run length while `mu > 0`.
- The warm and unstable equilibria, the fold, and the critical rate of Fang et al. unchanged.
- A zero-width ramp that is a constant, for every user of `ramp`.

**Non-Goals:**
- A full Budyko-Sellers albedo with a smooth ice line. The floor is the least change that gives a cold state.
- Runs of the bifurcation type past `mu = 0`, after 2500 years, where the absorbed radiation itself is negative.

## Decisions

- **Decided (user, 2026-12-07): floor the coalbedo, `max(b2 T^2 - a2, ice_coalbedo)`.** The coalbedo of the model is `1
  - albedo`, and an albedo that keeps rising as the planet cools is what removes the cold state. A floor is the albedo
  of an ice-covered planet. The balance becomes `c0 [-T^4 + c1 mu max(b2 T^2 - a2, ice_coalbedo)]`, written with the
  symbolic `max_symbolic` or `where` that the compiled functions already lower, as `ramp` does. Where the coalbedo
  exceeds the floor nothing changes, so every equilibrium above the kink and both tipping thresholds stay. Below it the
  cold equilibrium is `T_c = (c1 mu ice_coalbedo)^(1/4)`, stable since the drift there is `-T^4` plus a constant.
  Alternatives considered: a smaller solver step, ruled out by the run with `dt = 0.005`; a softplus floor, rejected
  since it moves the warm and unstable roots slightly and so the published thresholds; a terminal event at `T_-`,
  rejected since it drops the post-tipping state that the gallery plots.
- **Decided (user, 2026-12-07): per-type floors through `ice_coalbedo` on the interaction.** The floor is a model
  parameter, so it lives on `StochasticEnergyBalanceInteraction`, the interaction that holds the other parameters of
  the balance, as the declared parameter `ice_coalbedo: Annotated[float, NONNEGATIVE] = 0.0`, which keeps the
  interaction's own default behaviour where the coalbedo is positive. The system takes `ice_coalbedo=None`, the value
  of the type, and passes it to the interaction, as `nu` already defaults to `None` for the value of the type and
  keeps its one name in the system and the interaction. `TIPPING_TYPES` gains `'ice_coalbedo'` under the same name,
  so the concept has one name in the table, the system, and the interaction. The floor must stay below the coalbedo
  at `T_-` over the whole run, which is `0.0687` for the bifurcation type and `0.645` for the others:
  `0.05` for `'bifurcation'`, so `T_c = 134.8 K` at `mu = 0.68`, and `0.4` for `'noise'` and `'rate'`, an albedo of
  0.6, so `T_c = 249.7 K`. A pure-NumPy Euler-Maruyama check with these floors and the solver step `0.05` gave
  `134.99 K` for the bifurcation run until 800, `250.29 K` for the noise run until 3000, `303.29 K` for the rate run
  at `rho = 0.16`, and `249.67 K` at `rho = 0.2` and `0.25`. The floor has no variants, so it is a plain parameter,
  not a string option with settings.
- **A zero-width ramp is a step, fixed in `ramp`.** `ramp(t, start, end, height)` returns `step(t, start, height)`
  when `end == start`, with the existing `step` helper, before forming the quotient. The fix lives in the one helper,
  so `RampedFoldInteraction`, `LeadingFollowingCascadeSystem`, and any other law with a zero-width ramp get a constant
  after the start. The guard applies when `start` and `end` are numbers that compare equal; a symbolic end, such as
  `s.duration` in `physics/waves/_charged.py`, keeps the quotient, and an end before the start keeps its present
  meaning, a jump to `height` at the start. Alternative considered: special-casing `phi1 == phi0` in
  `RampedFoldInteraction` alone, rejected since every caller of `ramp` has the same division.
- **A positive `rate`.** `rate` of `RampedFoldInteraction` is annotated `RealSet.open(0, oo)`, so a zero rate is
  rejected by validation with the name of the parameter. A constant control is `phi1 = phi0`, not `rate = 0`.
- **Placement.** The `ramp` fix is step 2, a core operator used across fields. The floor is step 3, a recipe of one
  system in `physics/climate`.

## Risks / Trade-offs

- [The tipped temperatures depart from Fang et al., who stop at the tipping] → The docstring and the gallery state the
  floor and its values, and that equilibria above the kink are unchanged. The thresholds the paper reports are tested.
- [The kink of `max` lowers the order of the Heun and Milstein schemes at the kink] → The drift is continuous, and the
  kink lies far below both warm equilibria, so it is crossed once per tipping.
- [`mu` keeps falling in the bifurcation type and turns negative after 2500 years] → The docstring states that the
  model holds for `mu > 0`. Clamping `mu` is left out, since no run of the paper reaches it.
- [Seeded results of tipped runs change] → Only runs that left the physical domain change; warm runs are identical.

## Migration Plan

Release note under fixes: tipped Sutera-Fraedrich runs now settle at a cold equilibrium rather than at a negative
temperature or NaN, and zero-width ramps are steps. Users who need the old quartic pass `ice_coalbedo=0` and stop
the run before the tipping.
