## ADDED Requirements

### Requirement: Continuation is an experiment
The experiments layer SHALL follow a branch of fixed points or limit cycles of a system in one parameter as the
experiment function `continuation`, which takes a system or a factory of systems, clones it, prepares the clone once
with `data`, leaves the system of the user unchanged, and returns a `ContinuationResult`. It SHALL take the branch as
the string option `branch` with its settings in `branch_params`, and SHALL take no `horizon`, `executor`, or
`random_state`, since it runs no simulation.

#### Scenario: A branch of a ready-made system
- **WHEN** a user calls `continuation(SaddleNodeFormSystem(), 'saddle_node_form.mu', (-1.0, 1.0),
  start={'form.x': 1.0})`
- **THEN** it returns a `ContinuationResult` whose labels are `['fold']`, and the system passed in is not prepared

#### Scenario: Start values as data
- **WHEN** a user calls `continuation` with `data={'form.x': 1.0}` and no `start`
- **THEN** the branch starts from `x = 1`, as the clone is prepared with that start value

#### Scenario: Removed arguments
- **WHEN** a user calls `continuation(system, parameter, bounds, horizon=10)`
- **THEN** Python raises a `TypeError` for the unexpected keyword
