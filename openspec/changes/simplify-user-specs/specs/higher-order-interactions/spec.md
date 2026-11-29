## MODIFIED Requirements

### Requirement: Symbolic updates run in ordered phases
An `UpdateLaw` SHALL take a `phase`, and the phases of the `phases` of the solver, a dict of the settings of every
phase by name such as `IterationSolver(phases={'count': {}})`, SHALL run one after the other within a step on the
NumPy and Numba backends, each reading the states the phases before it set, with laws without a phase in the
default phase, first unless the `phases` place it. Without phases, every update law SHALL read
the states at the start of the step, as before.

#### Scenario: Payoffs then imitation in one step
- **WHEN** a symbolic grouping of neighbourhoods writes the payoffs in a first phase and `ImitationInteraction`
  copies the best neighbour by those payoffs in a second phase
- **THEN** the payoffs and strategies of every step equal a loop that computes the payoffs and then the copies, on both
  backends

#### Scenario: Update law in an undeclared phase
- **WHEN** an update law names a phase that the `phases` of the solver do not declare
- **THEN** compilation raises `ValidationError` naming the phase
