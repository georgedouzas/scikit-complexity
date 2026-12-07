## MODIFIED Requirements

### Requirement: Functions read tags
`simulate`, solvers, backends, analyses, and experiments SHALL declare the tags they support or need, and SHALL read
the tags of the system or of the trajectory before doing any work. `simulate` SHALL choose the default solver from the
tags, and SHALL reject a solver or a backend that does not support them, naming the tag.

#### Scenario: A solver that does not fit
- **WHEN** a system whose laws all have the law form `rate` is prepared with `GillespieSolver`
- **THEN** preparing raises a `TagError` naming the solver and the law form `rate`

#### Scenario: A jump law under an ODE solver
- **WHEN** a system with a jump law is prepared with an ODE solver such as `RungeKuttaSolver(method='euler')`
- **THEN** the jump runs as the rate laws of its mean, and no error is raised

#### Scenario: An analysis that needs a deterministic system
- **WHEN** a Lyapunov analysis is given a trajectory of a system whose randomness is `stochastic`
- **THEN** it raises an error that names the tag `randomness`
