# control Specification

## Purpose
Lets a user add bounded control inputs to any system, compute optimal controls, and analyse linearised
controllability.

## Requirements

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

### Requirement: Optimal control solvers minimise costs
The solvers `Pontryagin` and `Collocation` SHALL compute the controls that minimise a `StaticLaw` objective written
with `integral` and `final`, by Pontryagin's principle and by direct collocation. The controls are the values in
`over`, which no dynamic law changes, bounded by their domains. Each solver SHALL declare its support for continuous
time, rates, run objectives, and boundary laws, and validation SHALL report a system the solver cannot solve.

#### Scenario: Linear-quadratic agreement
- **WHEN** a user solves a scalar linear-quadratic problem written as
  `StaticLaw(objective=integral(q * x ** 2 + r * u ** 2) + final(f * x ** 2), over=[u])`, with `x` and `u` read by
  `get_value`, with both solvers
- **THEN** both controls match the analytic Riccati solution within 1e-3

#### Scenario: Bang-bang harvesting
- **WHEN** a user minimises the negative integral of the discounted harvest of a logistic resource over a bounded
  effort
- **THEN** the optimal effort switches between its bounds and holds the resource near the level that maximises
  discounted yield in between

#### Scenario: Unsupported system
- **WHEN** a system with a `DynamicLaw` that holds a `noise` is validated with the solver `Pontryagin`
- **THEN** the report says that the solver does not support noise

#### Scenario: Control changed by a law
- **WHEN** the `over` of a run objective names a value that a `DynamicLaw` changes
- **THEN** validation reports an error with the code `run-control-changed` whose path is the value and whose fix
  removes it from `over` or from the target of the dynamic law

### Requirement: Linearisations are analysed for control
The analysis layer SHALL linearise systems into state-space matrices with the controls named by their adaptive
constants, report controllability and observability ranks, and compute linear-quadratic regulator gains.

#### Scenario: Uncontrollable mode
- **WHEN** a user linearises two oscillators of which only one receives the control
- **THEN** the controllability rank is 2 of 4

### Requirement: Optimal control solvers take their objective
`PontryaginSolver` and `CollocationSolver` SHALL take the run objective of the system's `StaticLaw`, whose `integral`
holds the running cost and whose `final` holds the terminal cost, in place of the `controls` and `terminal` of the old
objective law. They SHALL raise a named error for a system without a run objective or a system under discrete time.

#### Scenario: Objective under discrete time
- **WHEN** a system with a run objective steps in discrete time through a `DynamicLaw` with an `update`
- **THEN** validation reports an issue with the code `run-objective-time` that says run objectives need continuous
  time

#### Scenario: Missing run objective
- **WHEN** a collocation solver prepares the compiled problem of a system whose laws hold no run objective
- **THEN** it raises a `SolverError` that says the solver needs a run objective

### Requirement: Run helpers belong to objectives
The helpers `integral` and `final` of `skcomplex.components.laws.utils` SHALL appear only in the objective of a
`StaticLaw`. Validation SHALL report an `integral` or a `final` in any other field of a law, and the fix SHALL name the
objective of a `StaticLaw`.

#### Scenario: Integral in a rate
- **WHEN** a `DynamicLaw` holds `rate=integral(s.get_value('plant.x') ** 2)`
- **THEN** validation reports one error whose path is the law's `rate` and whose fix names the objective of a
  `StaticLaw`

### Requirement: Coupled objectives form a game
Two or more `StaticLaw` objectives whose `over` sets are disjoint SHALL form a game when one of them reads the values
another is minimised over, and the compiler SHALL list the players by label. Objectives that do not read each other's
values SHALL stay separate minimisations. Until a solver of games exists, validation SHALL report a game as an issue
with the code `game-unsolved`.

#### Scenario: Two firms
- **WHEN** two `StaticLaw` objectives labelled `firm_a` and `firm_b` each minimise a cost over their own output, and
  each cost reads the output of the other firm
- **THEN** validation reports an issue with the code `game-unsolved` that names the players `firm_a` and `firm_b`

#### Scenario: Separate objectives
- **WHEN** two `StaticLaw` objectives over disjoint values read none of each other's values
- **THEN** validation reports no game, and each objective is minimised on its own
