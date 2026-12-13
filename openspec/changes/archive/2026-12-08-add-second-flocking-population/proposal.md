## Why

Issue #113: in `ActivePassiveFlockingSystem`, passive agents always have target speed 0, no flocking, and no random
force. So Charbonneau (2017) §10.5 cannot be built: calm agents with `(alpha, v0, eta) = (1, 0.02, 0.1)` and panicked
agents with `(0.1, 0.05, 10)`, both flocking with their own parameters. The issue asks for per-population parameters:
the target speed `v0`, the flocking strength `alpha`, the noise `eta`, and the damping `mu`. The Collective motion
chapter that needs it uses a NumPy/SciPy fallback instead; with the panicked fraction set to 0 that fallback matches the
package's all-active run, speed 0.120 and order 1.000.

Still reproduces on the current code (2026-12-07, after `simplify-user-specs`, which reworked the system into
`TargetSpeedInteraction(active=...)` and `VelocityFlockingInteraction(activity=...)`). The laws are
`mu (active v0 - |v|) v / |v|`, the noise `active eta`, and the flocking force `active alpha V / |V|`, so a member with
`active = 0` has no target speed, no noise, and no flocking, whatever the parameters. A run of 4 agents, 1 active, with
`alpha=1`, `eta=10`, a flocking radius of 200 covering the whole box of side 100, and `mu=10` gives the passive speeds
after 0.2 time units as `[0.134, 0.134, 0.134]` of their start, the deterministic decay `exp(-mu t) = 0.135`: the
passive agents feel neither the noise of 10 nor the flocking of their neighbours. The signature of the system has a
single `alpha`, `v0`, `mu`, and `eta`.

## What Changes

- **BREAKING (interactions)**: `TargetSpeedInteraction` holds `mu`, `v0`, and `eta` per member, with
  `PerMember('target')`, a number for every member or one value per member, and drops the mark `active`. Its laws
  become `mu (v0 - |v|) v / |v|` and the noise `eta`, so a passive agent is one whose `v0` and `eta` are 0.
- **BREAKING (interactions)**: `VelocityFlockingInteraction` holds `alpha` per member and drops `activity`; a member
  with `alpha = 0` does not flock.
- `ActivePassiveFlockingSystem` gains the parameters of its second population, `passive_alpha`, `passive_v0`,
  `passive_eta`, and `passive_mu`, whose defaults 0, 0, 0, and `None` (the same `mu`) keep section 10.4 unchanged. With
  them the system builds the calm and panicked crowd of section 10.5. The first `n_active` members form the first
  population, as now. The prefix `passive_` keeps the words of `n_active`, `active_distance`, and `passive_distance`.
- The observables `velocity_x`, `velocity_y`, `mean_speed`, `polarization`, `active_distance`, and
  `passive_distance` keep their names and meaning, and read the two populations from the member order instead of the
  mark `propulsion.active`.
- `n_active` may equal `n_agents`, and may be 0 when the second population moves, so a crowd of only panicked agents
  is allowed.
- A gallery example of the panic of section 10.5.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: adds requirements for the per-member propulsion and flocking of the active matter interactions
  and for the second population of `ActivePassiveFlockingSystem`.

## Impact

- Code: `src/skcomplex/systems/physics/active_matter/_active_passive.py`.
- Tests: `tests/systems/physics/active_matter/test_active_passive.py`.
- Docs: `docs/examples/physics/active_matter/plot_active_passive_flocking.py` (reads `propulsion.active` today) with a new
  section on the panicked crowd of section 10.5, and the source `Ch 10.5` on the `active_passive_flocking` entry of
  `docs/overview/inventory.toml`. The gallery allows one example per system, so the crowd is a section, not its own
  example.
- Breaking for code that builds `TargetSpeedInteraction(active=...)` or `VelocityFlockingInteraction(activity=...)`
  directly, or reads `propulsion.active` from a trajectory. The system's own results with its defaults are unchanged.
- No new dependencies.
