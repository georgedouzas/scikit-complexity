## MODIFIED Requirements

### Requirement: Ready-made systems are classes with model parameters
Every ready-made system SHALL be a class deriving from `BaseSystem`, whose constructor only stores the model's own
parameters and its settings, and whose private `_build_system` returns the `System` of its components.
`BaseSystem._prepare` SHALL build, configure, and prepare that `System` and set `system_` and the attributes it
derives, so no ready-made system writes `prepare` or sets `system_` itself. `get_params`, `set_params`, and `clone`
SHALL work on the model parameters and the settings.

#### Scenario: Changing a model parameter
- **WHEN** a user calls `SIRSystem(beta=0.3).set_params(beta=0.5).prepare().simulate(horizon=10)`
- **THEN** the run uses the infection rate 0.5, and `get_params()` returns `beta=0.5`

#### Scenario: Preparing a ready-made system
- **WHEN** a user calls `prepare` on a ready-made system
- **THEN** `BaseSystem._prepare` calls `_build_system`, applies the observables, the solver, and the backend of the
  ready-made system to the built `System`, prepares it, and sets `system_`, `states_`, `parameters_`, `equations_`,
  `form_`, `solver_`, and `backend_`

#### Scenario: A user system class
- **WHEN** a user writes a `BaseSystem` subclass whose `_build_system` returns `System(self.label, elements=[...],
  interactions=[...])`, and prepares it with `solver='scipy_ode'`
- **THEN** `system_` is the prepared `System`, its solver is the SciPy solver, and `states_` names the states of its
  elements

### Requirement: Prepare keeps what it derives and simulate returns its trajectory
`prepare` SHALL return the object and keep what it derives in attributes ending in `_`, such as `form_` on a system
and `laws_` on an interaction. A system's `prepare` SHALL take the history as its one argument `data`, as `fit` takes
`X` and `y`, and keep what it learns, `bindings_`, `initial_state_`, and `start_time_`. `simulate` and the experiment
and analysis functions SHALL return their results, and engine classes SHALL keep theirs in documented attributes.

#### Scenario: A system's problem
- **WHEN** a user prepares a system of rate laws
- **THEN** `prepare()` returns the system, and `form_` is the ordinary differential equations

#### Scenario: A simulation returns its trajectory
- **WHEN** a user prepares a system with two different start values in turn and calls `system.simulate(horizon=20)`
  after each
- **THEN** each call returns its own trajectory, and the system stores neither

#### Scenario: Prepare takes the history
- **WHEN** a user calls `system.prepare(data)` with observed series
- **THEN** it returns the system, and `bindings_` names the role each data variable took

## ADDED Requirements

### Requirement: Settings, history, and query have one place each
A system SHALL take the model and how it is computed in its constructor, the history in `prepare(data)`, and the query
in `simulate(horizon, data)`, as an estimator takes its settings, `fit(X, y)`, and `predict(X)`. No value SHALL be
accepted in two of these places, so the constructor takes no end time or frame spacing and `simulate` takes no start
values.

#### Scenario: Settings of a system
- **WHEN** a user calls `get_params()` on a ready-made system
- **THEN** it holds the model parameters, `random_state`, `observables`, `invariants`, `bindings`, `learning`,
  `learning_params`, `solver`, `solver_params`, `backend`, and `backend_params`, and neither `until` nor `dt`

#### Scenario: A value in the wrong place
- **WHEN** a user builds a ready-made system with `until=10`
- **THEN** Python raises a `TypeError` for the unexpected keyword
