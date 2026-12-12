## ADDED Requirements

### Requirement: Ready-made systems are classes on a base system
Every ready-made system SHALL be a class on `BaseSystem`, or on a general system of `skcomplex.systems.general`, in the
module of its subfield. It SHALL take its model parameters and settings as constructor arguments, with no `until` or
`dt`, no default horizon, and no setting as a class attribute, and SHALL give its topics as `_topics` and its
references in its docstring. `all_systems()` SHALL find every such class and no general system.

#### Scenario: Browse the catalog
- **WHEN** a user calls `all_systems(field='biology')` or `all_systems(field='biology/ecology')`
- **THEN** the result holds the name and class of every system of that field or subfield, each class gives its field
  through `get_field()`, and its docstring lists its references in a References section, as scikit-learn keeps
  references in docstrings

#### Scenario: General systems are bases, not entries
- **WHEN** a ready-made system derives from `ReactionNetworkSystem`, `DynamicalSystem`, `NetworkDynamicalSystem`,
  `ReactionDiffusionSystem`, or `StockFlowSystem` of `skcomplex.systems.general`
- **THEN** `all_systems()` lists the ready-made system and none of those general systems

#### Scenario: Settings are constructor arguments
- **WHEN** a reviewer reads a ready-made system class
- **THEN** its constructor takes `observables`, `invariants`, and `random_state`, which `simulate` reads, it takes no
  `until` or `dt`, and no class attribute holds a setting or a horizon

#### Scenario: Create by name
- **WHEN** a user builds `LotkaVolterraSystem(a=0.2)`, imported from `skcomplex.systems.biology.ecology`
- **THEN** the result is a system that `simulate(horizon=50)` runs like the same system built from its components

## MODIFIED Requirements

### Requirement: Rebasing keeps a system's interface and results
Rebasing a ready-made system onto a general system SHALL keep its public name, its import path, its constructor
parameters with their defaults, its state and observable names, its tags, and its trajectory. A rebase that changes any
of these SHALL NOT be made, and the system SHALL keep its base.

#### Scenario: Same trajectory
- **WHEN** a rebased system is simulated with its defaults, `random_state=0` where it takes one, and one stated
  horizon, before and after the rebase
- **THEN** both trajectories hold the same names and equal values

#### Scenario: Same parameters
- **WHEN** a user calls `get_params()` on a rebased system
- **THEN** the result equals the one before the rebase

## REMOVED Requirements

### Requirement: Ready-made systems are classes
**Reason**: Replaced by "Ready-made systems are classes on a base system", which keeps no tuned horizon.
**Migration**: Pass `horizon` to `simulate`.
