## MODIFIED Requirements

### Requirement: Symbolic updates run in ordered phases
The `phases` of the solver, such as `IterationSolver(phases={'count': {'laws': ['payoff']}})`, SHALL place each
`DynamicLaw` with an `update` in a phase by its label, and the phases SHALL run in order within a step on the NumPy and
Numba backends, each reading the states the phases before it set. A law that no phase names SHALL run in the default
phase, first. Without phases, every update SHALL read the states at the start of the step.

#### Scenario: Payoffs then imitation in one step
- **WHEN** a symbolic grouping of neighbourhoods writes the payoffs in a first phase and `ImitationInteraction`
  copies the best neighbour by those payoffs in a second phase
- **THEN** the payoffs and strategies of every step equal a loop that computes the payoffs and then the copies, on both
  backends

#### Scenario: Update law in an undeclared phase
- **WHEN** the `phases` of the solver name a law label that no law of the system has
- **THEN** validation reports the issue `law-unknown` naming the label

### Requirement: Networks grow by hyperedges
A jump of a `DynamicLaw` that names the role `created` SHALL add every new node together with a hyperedge of size `k`
holding it and `k - 1` existing nodes, through a `change` that adds 1 to the count `s.hyperedge(...)` of those nodes.

#### Scenario: Triangle attachment
- **WHEN** a growing network adds 50 nodes from one triangle by a jump whose `change` adds a hyperedge of size 3
- **THEN** it holds 51 triangles, and every new node lies in at least one of them
