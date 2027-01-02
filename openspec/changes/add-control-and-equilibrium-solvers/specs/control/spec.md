## ADDED Requirements

### Requirement: Optimal control runs in discrete time
`OptimalControlSolver` SHALL solve a run objective of a system under discrete time, with the methods `'collocation'`
and `'shooting'`, by the recursion of its update laws.

#### Scenario: Discrete linear-quadratic agreement
- **WHEN** a user solves a scalar discrete-time linear-quadratic problem with the method `'shooting'`
- **THEN** the controls match the solution of the discrete Riccati equation within 1e-6

### Requirement: Noisy runs are controlled by path integrals
`OptimalControlSolver(method='path-integral')` SHALL solve a run objective of a system with noise by drawing `paths`
runs with the current controls, weighting each by `exp(-J / temperature)` with `J` its cost, and moving the controls
to the weighted mean of the perturbed controls, for `iterations` rounds.

#### Scenario: Noisy linear-quadratic agreement
- **WHEN** a scalar linear-quadratic problem with additive noise is solved with 2000 paths and a fixed seed
- **THEN** the controls match the Riccati solution of the problem without noise within 5e-2

#### Scenario: Repeatable with a seed
- **WHEN** the same noisy problem is solved twice with the same `random_state`
- **THEN** both runs return the same controls

### Requirement: Direct methods need the control extra
The methods `'collocation'` and `'shooting'` SHALL run through CasADi from the extra `control`, and without it SHALL
raise `MissingExtraError` naming `control`. The method `'pontryagin'` SHALL need no extra.

#### Scenario: Missing extra
- **WHEN** a user runs `OptimalControlSolver(method='collocation')` in the core install
- **THEN** a `MissingExtraError` names the extra `control`

#### Scenario: Pontryagin in the core install
- **WHEN** a user runs `OptimalControlSolver(method='pontryagin')` on a linear-quadratic problem in the core install
- **THEN** the controls match the Riccati solution within 1e-3

## MODIFIED Requirements

### Requirement: Optimal control solvers minimise costs
`OptimalControlSolver` SHALL compute the values of the controls named in the `over` of a run objective that minimise
it over the horizon of a run, by direct collocation, by multiple shooting, by Pontryagin's principle with a two-point
boundary solve, or by path integrals. Each method SHALL declare the times, laws, and noise it supports, and validation
SHALL report a system that the chosen method cannot solve.

#### Scenario: Linear-quadratic agreement
- **WHEN** a user solves a scalar linear-quadratic problem with the methods `'collocation'`, `'shooting'`, and
  `'pontryagin'`
- **THEN** every control matches the analytic Riccati solution within 1e-3

#### Scenario: Bang-bang harvesting
- **WHEN** a user maximises the discounted harvest of a logistic resource with bounded effort
- **THEN** the optimal effort switches between its bounds and holds the resource near the level that maximises
  discounted yield in between

#### Scenario: Unsupported system
- **WHEN** a system with noise is validated with the method `'pontryagin'`
- **THEN** the report says that the method does not support noise and names the method `'path-integral'`

### Requirement: Optimal control solvers take their objective
`OptimalControlSolver` SHALL take its objective from the run objective of a `StaticLaw`, written with `integral` and
`final`, and SHALL raise a named error for a system that holds no run objective.

#### Scenario: Objective under discrete time
- **WHEN** the method `'collocation'` runs a run objective of a system declared with discrete time
- **THEN** the run returns the controls of the discrete problem, with no error

#### Scenario: No run objective
- **WHEN** `OptimalControlSolver` runs a system whose laws hold no `integral` or `final`
- **THEN** the run raises a named error that says the solver needs a run objective
