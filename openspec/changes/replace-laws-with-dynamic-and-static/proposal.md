## Why

A law is one of seven classes today, `RateLaw`, `NoiseLaw`, `JumpLaw`, `UpdateLaw`, `ConstraintLaw`, `EventLaw`, and
`ObjectiveLaw`, and the set is partly redundant. Five of them describe one thing, how a state changes over time:
a drift, a diffusion, jumps at random times, jumps forced at a boundary, and a step in discrete time. The other two
describe another thing, which states are allowed or likely: a hard constraint and a soft objective. The classes also
carry about 45 fields, and most of them describe the engine rather than the model: `UpdateLaw` alone has 18, among
them schedules, phases, activity, and 15 settings of network requests. Two kinds of model have no clean place at all:
optimal control hides in `ObjectiveLaw(controls=..., terminal=...)`, and changes to a network's structure hide in the
`request` of an update or a jump.

## What Changes

- **BREAKING** The seven law classes, and the operator laws `GeneratorLaw` and `DissipatorLaw` that
  `reduce-library-to-core` keeps in the library, leave the public surface. Two laws take their place, both written
  the way of scikit-learn estimators, with a keyword-only constructor that only stores its arguments, `get_params`,
  `set_params`, and `clone`, and checks that run when the owner is prepared:
  - `DynamicLaw(*, target, rate, noise, noise_params, update, increment, update_params, jumps, events, label)` says
    how states change: a rate of change in continuous time, a random kick added to it, the next value or the change
    of a step in discrete time, jumps at random times or with a waiting time, and events that reset states when a
    condition crosses zero.
  - `StaticLaw(*, constraint, objective, over, active, objective_params, label)` says which states are allowed or
chosen: an equation or
    an inequality that must hold, and an objective that the states in `over` minimise or are sampled by.
- **BREAKING** Settings that describe in which order laws run, `schedule` and `phase`, move to the solvers, keyed
  by the label of the law. `activity` and the `order` of a schedule become keys of `update_params`, and `infeasible`
  and `duals` keys of the `objective_params` of a `StaticLaw`, since they are expressions or choices of the model.
- **BREAKING** A network's structure becomes state. An edge has a count that laws read as `s.edge(a, b)` and change by
  jumps or updates, and a jump creates a member through the role `created` and removes one by changing its count. The
  11 request kinds and their 15 settings are removed. Where a change happens is the frequency of a jump over the pairs
  of members it binds, so attachment by degree and closing of triangles are expressions.
- **BREAKING** Optimal control becomes a `StaticLaw` whose objective integrates over the run, written with the helpers
  `integral` and `final`, over values that no dynamic law changes. `controls` and `terminal` are removed.
- Several `StaticLaw` objectives that each own different values in `over` form a game, whose solution is a Nash
  equilibrium. Change `add-control-and-equilibrium-solvers` adds the solvers.
- The compiler lowers each public law into the terms it holds, and the forms, the solvers, and every private law of
  today keep working on those terms.
- Every docstring, test, user guide page, gallery script, and shared gallery module is rewritten with the two laws,
  including the rewriting laws of the gallery.
- The active changes are rewritten with the two laws and posted again to their issues.
- The constitution names the two laws in its Project Profile. Version 3.0.0.

## Capabilities

### New Capabilities

- `law-kinds`: the two laws, their fields and the checks of their fields, how a law's terms decide its form, and
  the run objectives and games they express.

### Modified Capabilities

- `adaptive-networks`: the structure of a network as state, the role `created`, frequencies over pairs, and the
  removal of requests.
- `control`: optimal control through a run objective of a `StaticLaw`.
- `system-modeling`, `general-mechanisms`, `base-interfaces`, `system-validation`, `group-cellular-automata`,
  `constraint-based-models`, `system-dynamics-import`, `complex-states`, `acausal-components`, `algebraic-models`,
  `higher-order-interactions`, `molecular-structures`, `fractional-dynamics`, `link-fields`, `lattice-dynamics`,
  `phase-space-fields`, `search-processes`, `spatial-fields`, `package-layout`, `simulation`, `user-documentation`: the
  laws in their requirements and scenarios.

## Impact

- `src/skcomplex/components/laws`: the two laws and the helpers `integral`, `final`, `move_links`, and `copy_links`.
  The seven classes become private terms.
- `src/skcomplex/engine/compile`: a pass that lowers the public laws into terms, the census, the request passes
  replaced by structural jumps, and the forms table keyed on terms.
- `src/skcomplex/engine/problems/_topology_kernel.py` and the network spaces: edge counts as state, sampling over
  pairs.
- `src/skcomplex/engine/solvers`: the schedules and phases of laws by label.
- 125 calls of the seven classes in the library, about 1100 in the tests, 366 in the user guide, 10 in the README and
  gallery pages, and about 1340 in the gallery scripts and shared modules that change `reduce-library-to-core`
  produces.
- `openspec/constitution.md` and the active changes with their issues.
- This change follows `reduce-library-to-core`, and its paths are the paths after that change.
