## Context

`src/skcomplex/systems/physics/active_matter/_active_passive.py` builds `ActivePassiveFlockingSystem` from one group
`agents` (`FlockingAgentElement`, states `x` and `x'`) and three interactions:

- `SoftRepulsionInteraction('repulsion')`, unchanged by this change.
- `TargetSpeedInteraction('propulsion')` with scalar `mu`, `v0`, `eta` and the mark
  `active: Annotated[npt.ArrayLike, PerMember('target'), FiniteEnumeratedSet([0, 1])]`. Its laws are
  `RateLaw(x'', v mu (active v0 - |v|) / |v|)` and `NoiseLaw(x'', active eta)`.
- `VelocityFlockingInteraction('flocking')` with scalar `alpha` and `activity`, the label of the interaction whose
  `active` it multiplies the force by.

The observables `velocity_x`, `velocity_y`, and `mean_speed` are group observables that multiply by
`member.propulsion.active`, and `active_distance` and `passive_distance` select members by
`values['propulsion.active']`. The system puts the active agents first, `np.arange(n_agents) < n_active`, and the
gallery example reads `propulsion.active`. The `simplify-user-specs` refactor fixed that model parameters and values
per member live on interactions, with `PerMember(role)`, and elements hold only states.

## Goals / Non-Goals

**Goals:**
- Any member can have its own `mu`, `v0`, `eta`, and `alpha`, so two populations, or a spread of values, are
  expressible with the existing interactions.
- The system exposes the second population with defaults that reproduce section 10.4 bit for bit.

**Non-Goals:**
- Per-member repulsion or radius. Agents of section 10.5 share their size.
- More than two populations at the system level. A user who wants more passes arrays to the interactions directly.
- New observables per population beyond the existing ones (open question).

## Decisions

- **Decided (user, 2026-12-07): values per member instead of a mark.** `mu`, `v0`, and `eta` of
  `TargetSpeedInteraction` and `alpha` of `VelocityFlockingInteraction` become
  `Annotated[npt.ArrayLike, PerMember('target'), ...]` with their current defaults, read in the laws as `s.mu`,
  `s.v0`, `s.eta`, and `s.alpha`, as `weights` of the Hopfield interaction and `threshold` of the diffusion
  interaction are read. The model parameters and the values per member live on the interactions, as the constitution
  and `simplify-user-specs` require, and the element keeps only its states. The mark `active` and the argument
  `activity` are removed, since with values per member they would state a second time what `v0`, `eta`, and `alpha`
  already say, which the constitution forbids ("what can be derived from what is already kept MUST NOT be stored").
  The non-breaking alternative, which kept `active` and added scalar second-population values to the interactions, is
  dropped: it hard-coded two populations into general interactions and kept a redundant mark.
- **System parameters of the second population.** `ActivePassiveFlockingSystem` gains `passive_alpha=0.0`,
  `passive_v0=0.0`, `passive_eta=0.0`, and `passive_mu=None`, where `None` means the same `mu`. `_build_system`
  expands each pair to an array of `n_agents` values with `np.where(np.arange(n_agents) < n_active, first, second)`,
  and scales both noises by `sqrt(time_step / 3)` as now. With the defaults the arrays hold the products the former
  laws formed, `active v0` and `active eta`, so the trajectories agree to rounding. The docstring says that in
  section 10.5 the first population is the calm one and the second the panicked one.
- **Decided (user, 2026-12-07): the names `passive_*` stay.** The system already names its two populations by the
  words of section 10.4: `n_active` counts the first, and the observables `active_distance` and `passive_distance`
  read each. `passive_alpha`, `passive_v0`, `passive_eta`, and `passive_mu` complete that vocabulary, one name per
  concept within the system. No other system of the library names a second population by a prefix that would be a
  better scikit-style precedent: the `second_` parameters of the library, such as `second_benefit`, `second_weight`,
  and `second_score`, name a second good or score, not a population, and a rename such as `second_v0` would leave
  `n_active` and `active_distance` in the old words or widen this change into renaming them too.
- **Population from member order.** The observables read the first population as the first `n_active` members, bound
  with `functools.partial` as `size` is today. The group observables `velocity_x`, `velocity_y`, and `mean_speed` turn
  into numeric observables over `values["agents.x'"][:n_active]`, so they no longer need a mark. `polarization` is 0
  when the first population is empty or at rest, instead of a division by zero.
- **`n_active` from 0 to `n_agents`.** `_check` accepts 0, and the error names the range `0 <= n_active <= n_agents`.
- **Placement.** Step 3, recipes of one field in `systems/physics/active_matter`. No core change: `PerMember` already
  exists and the backends broadcast per-member parameters in rate and noise laws.

## Risks / Trade-offs

- [Breaking the interactions' signatures] → Only this module and its example use them (grep of `src`, `docs`,
  `tests`). The change is marked breaking, and the commit message names the removed arguments.
- [Per-member noise amplitude in the SDE lowering] → A test checks that one agent with `eta = 0` stays deterministic
  next to one with `eta = 1`, on Numba and on the default backend.
- [Bitwise equality of the defaults] → If the Numba lowering reorders `active * v0`, the equality scenario holds to
  1e-10 rather than exactly, as the spec states.

## Migration Plan

Code that built `TargetSpeedInteraction(active=a, v0=v)` passes `v0=a * v` and `eta=a * eta`, and
`VelocityFlockingInteraction(activity='propulsion', alpha=x)` passes `alpha=a * x`. Code that read `propulsion.active`
reads the first `n_active` members, or `propulsion.v0 > 0`.

## Open Questions

- Whether to add observables of the second population (its mean speed and polarization) for section 10.5. They can be
  added later as catalog observables without changing these requirements.
