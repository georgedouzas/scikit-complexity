## ADDED Requirements

### Requirement: A simulation takes its horizon from the call
`system.simulate(horizon=...)` on a prepared system SHALL run to the horizon of the call, an end time or an array of
frame times. No system SHALL keep a default horizon. A static system SHALL need none, and any other system called
without one SHALL raise a `ValidationError` that shows how to pass one.

#### Scenario: Passed end time
- **WHEN** a user calls `system.prepare().simulate(horizon=5)`
- **THEN** the run ends at time 5

#### Scenario: No end time
- **WHEN** a user calls `SIRSystem().prepare().simulate()` with no horizon
- **THEN** it raises a `ValidationError` that shows `simulate(horizon=10)` and an array of frame times

#### Scenario: Static system
- **WHEN** a user calls `simulate()` on a prepared static system
- **THEN** it returns the one frame at the start time

#### Scenario: No default on the class
- **WHEN** a reviewer reads `BaseSystem` and the ready-made systems
- **THEN** no class sets `_horizon`, and no docstring states a default run

#### Scenario: No run settings on the constructor
- **WHEN** a user builds `System(until=5.0)` or `LotkaVolterraSystem(dt=0.1)`
- **THEN** Python raises a `TypeError` for the unexpected keyword

### Requirement: Simulating runs a prepared system
`system.simulate(horizon, data=None, observers=(), ...)` SHALL run a prepared system from its prepared state through
the times of `horizon`, with the drivers of `data`, and return a `TrajectoryResult`, as `predict` follows `fit`. The
solver and the backend SHALL be settings of the system, chosen by `prepare` when left as `'auto'`, and observers, such
as a Rerun recording, SHALL take the role of callbacks.

#### Scenario: Simulating a ready-made system
- **WHEN** a user calls `SIRSystem().prepare().simulate(horizon=10)`
- **THEN** it returns a trajectory of the system up to time 10, with the solver `prepare` chose

#### Scenario: Settings of a system class
- **WHEN** a user calls `SIRSystem().prepare().simulate(horizon=10)` with no other arguments
- **THEN** the run uses the solver, observables, and initial state the class sets

#### Scenario: No removed arguments
- **WHEN** a user calls `simulate(until=10)`, `simulate(dt=0.1)`, `simulate(initial_state={...})` or
  `simulate(schedule={...})`
- **THEN** Python raises a `TypeError` for the unexpected keyword

## REMOVED Requirements

### Requirement: A simulation holds a default end time
**Reason**: A default horizon kept in a private class attribute is invisible to `get_params` and `set_params`.
**Migration**: Pass `horizon` to `simulate`.

### Requirement: Simulating is a method of a prepared system
**Reason**: Replaced by "Simulating runs a prepared system", which takes the horizon from the call.
**Migration**: Pass `horizon` to `simulate`.
