## RENAMED Requirements

- FROM: `### Requirement: Controls are bounded adaptive parameters`
- TO: `### Requirement: Controls are bounded adaptive constants`

## MODIFIED Requirements

### Requirement: Controls are bounded adaptive constants
A constant declared adaptive SHALL accept bounds, so it is a control input that laws use like a constant, supplied by
a schedule, an optimal solution, or a controller, and recorded in trajectories. Validation SHALL report an initial value
outside the bounds.

#### Scenario: Scheduled control
- **WHEN** a bounded adaptive constant follows a schedule of values over time
- **THEN** the laws read the scheduled value at every step, and the trajectory records it

#### Scenario: Control outside its bounds
- **WHEN** an adaptive constant with bounds `(0, 1)` is given the initial value 2
- **THEN** `validate()` reports one error whose path is the constant and whose fix names its bounds

### Requirement: Linearisations are analysed for control
The analysis layer SHALL linearise systems into state-space matrices with the controls named by their adaptive
constants, report controllability and observability ranks, and compute linear-quadratic regulator gains.

#### Scenario: Uncontrollable mode
- **WHEN** a user linearises two oscillators of which only one receives the control
- **THEN** the controllability rank is 2 of 4
