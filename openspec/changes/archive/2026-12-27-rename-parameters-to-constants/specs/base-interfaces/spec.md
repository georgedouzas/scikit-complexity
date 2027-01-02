## RENAMED Requirements

- FROM: `### Requirement: Ready-made systems are classes with model parameters`
- TO: `### Requirement: Ready-made systems are classes with model constants`

## MODIFIED Requirements

### Requirement: Values carry fields and validate when prepared
A public value outside the systems SHALL be a class only when it has behaviour, is a law or a law operand, belongs
to the contract of solvers, backends and observers, or is a returned result. A variant SHALL be a string option of
its owner, a group of values SHALL be plain params, a tuple or a dict, and the owner SHALL check them in `_check`
when it is prepared. A remaining value SHALL be a frozen `BaseSpec` named with the suffix `Spec`.

#### Scenario: Invalid law
- **WHEN** a component returns a `DynamicLaw` whose `rate` is a NumPy array, and the system is prepared
- **THEN** the law is created without error, and preparing raises an error that names the component and the law

#### Scenario: Terms by value
- **WHEN** a law kind is pickled and loaded in another process
- **THEN** it equals the registered kind with `==`

#### Scenario: Unknown option
- **WHEN** an owner that took a variant spec is given an unknown string for that option and is prepared
- **THEN** a `ValidationError` names the owner, the option and its allowed values

### Requirement: Running needs preparing
`simulate` SHALL raise `NotPreparedError` on a system that was not prepared or whose params changed since it was
prepared, and `run` SHALL raise it on an engine object that was not prepared. No main public method SHALL prepare an
object on its own.

#### Scenario: Running before preparing
- **WHEN** a user runs an `RK4Solver()` without preparing it
- **THEN** the run raises `NotPreparedError`, which names the solver and asks for `prepare`

#### Scenario: A spec runs without preparing
- **WHEN** a user looks for `run` on a spec
- **THEN** it does not exist, since a spec is a value and not an estimator

#### Scenario: Simulating before preparing
- **WHEN** a user calls `simulate` on a system that was never prepared
- **THEN** it raises `NotPreparedError`, which names the system and asks for `prepare`

#### Scenario: Parameters changed after preparing
- **WHEN** a user prepares a system, calls `set_params(gravity__g=1.62)`, and then `simulate`
- **THEN** it raises `NotPreparedError`, which names the changed param

### Requirement: Systems form a class hierarchy
`BaseSystem` SHALL be the base of every system: it SHALL hold `prepare`, `run`, `get_tags()` derived from the
components, nesting, and the passing of model constants down to the components. `System(BaseSystem)` SHALL
be the generic composite of elements, interactions, and nested systems. A class SHALL NOT be chosen by mathematical
form, which the tags give.

#### Scenario: Generic composite
- **WHEN** a user builds `System(elements=[...], interactions=[...])`
- **THEN** it is a `BaseSystem`, and its tags come from its components

### Requirement: Ready-made systems are classes with model constants
Every system class besides `System` SHALL derive from `BaseSystem`, whose constructor only stores the model's own
constants and its settings, and whose private `_build_system` returns the `System` of its components.
`BaseSystem._prepare` SHALL build, configure, and prepare that `System` and set `system_` and the attributes it
derives, so no system class writes `prepare` or sets `system_` itself. `get_params`, `set_params`, and `clone`
SHALL work on the model constants and the settings.

#### Scenario: Changing a model parameter
- **WHEN** a user builds an SIR system class from three elements and jump laws with `beta=0.3`, and calls
  `set_params(beta=0.5).prepare().simulate(horizon=10)` on it
- **THEN** the run uses the infection rate 0.5, and `get_params()` returns `beta=0.5`

#### Scenario: Preparing a ready-made system
- **WHEN** a user calls `prepare` on an instance of a system class
- **THEN** `BaseSystem._prepare` calls `_build_system`, applies the observables, the solver, and the backend of the
  system class to the built `System`, prepares it, and sets `system_`, `states_`, `constants_`, `equations_`,
  `form_`, `solver_`, and `backend_`

#### Scenario: A user system class
- **WHEN** a user writes a `BaseSystem` subclass whose `_build_system` returns `System(self.label, elements=[...],
  interactions=[...])`, and prepares it with `solver='scipy_ode'`
- **THEN** `system_` is the prepared `System`, its solver is the SciPy solver, and `states_` names the states of its
  elements

### Requirement: Each family has prepare and its own verb
Systems SHALL have `prepare` and `simulate`. Solvers, backends, observers, compilers, and kernels SHALL have `prepare`
and `run`, which the system calls. Elements, interactions, spaces, and neighbourhoods SHALL have `prepare` alone.

#### Scenario: Listing the verbs
- **WHEN** a test lists the public methods of the public classes of `skcomplex`
- **THEN** systems have `prepare` and `simulate`, engine classes have `prepare` and `run`, and the other components
  have `prepare` and the param methods

### Requirement: Engine bases share prepare and run
Every base of an engine class SHALL derive from `BaseConfig` in `skcomplex.base`, which defines `prepare(context)`
and `run(input, final=False)` and calls the abstract hooks `_prepare` and `_run`. `BaseSystem` SHALL define `prepare`
and `simulate`. `BaseComponent` SHALL give params, cloning, tags, and `prepare`, and no `run`. No public `check`
SHALL exist.

#### Scenario: One vocabulary in the engine
- **WHEN** a user calls `prepare(...)` and `run(...)` on a solver, a backend, and an observer
- **THEN** every call works, and every class is a `BaseConfig`

#### Scenario: A missing hook
- **WHEN** a user writes an engine class that implements `_prepare` but not `_run`, and creates it
- **THEN** creating it raises a `TypeError` that names `_run`

### Requirement: Values live beside the classes that use them
No specs package SHALL exist. A value that users build or read SHALL live in the package of the class that uses it, the
only declaration SHALL be `RoleSpec`, exported from `skcomplex.components`, with the role type `Role` of
`skcomplex.types`, and no class SHALL declare
the states or constants of an element, which its laws decide. Engine records SHALL be private dataclasses beside the
code that uses them.

#### Scenario: The declarations
- **WHEN** a user imports `RoleSpec` from `skcomplex.components` and `Role` from `skcomplex.types`
- **THEN** both imports succeed, and importing `skcomplex.specs` fails

#### Scenario: No engine record in the public API
- **WHEN** a test lists the public classes of `skcomplex`
- **THEN** no engine record, such as the lowered functions, the draw log, or the event records of a run, is among
  them, and every public class that ends with `Spec` is a value that a system, a test, or a document builds or reads

### Requirement: Settings, history, and query have one place each
A system SHALL take the model and how it is computed in its constructor, the history in `prepare(data)`, and the query
in `simulate(horizon, data)`, as an estimator takes its settings, `fit(X, y)`, and `predict(X)`. No value SHALL be
accepted in two of these places, so the constructor takes no end time or frame spacing and `simulate` takes no start
values.

#### Scenario: Settings of a system
- **WHEN** a user calls `get_params()` on an instance of a system class
- **THEN** it holds the model constants, `random_state`, `observables`, `invariants`, `bindings`, `learning`,
  `learning_params`, `solver`, `solver_params`, `backend`, and `backend_params`, and neither `until` nor `dt`

#### Scenario: A value in the wrong place
- **WHEN** a user builds `System` with `until=10`
- **THEN** Python raises a `TypeError` for the unexpected keyword

### Requirement: Preparing checks settings first
`prepare` SHALL check the settings of an object, and the specs it owns, at the start of `_prepare`, before the object
derives anything or sets any attribute ending in `_`, raising the error that names the component and the argument at
fault. A bad setting SHALL be reported before a missing or wrong context.

#### Scenario: An invalid setting without a context
- **WHEN** a user prepares a compiler that has an invalid setting and passes no system
- **THEN** the error names the setting, not the missing system

#### Scenario: Changing a setting
- **WHEN** a user prepares an object, sets a param to an invalid value with `set_params`, and prepares it again
- **THEN** the second `prepare` raises an error that names the param

#### Scenario: Removed names
- **WHEN** a user lists the attributes of `BaseConfig`, `BaseSpec`, and `BaseComponent`, and the names in
  `skcomplex.errors`
- **THEN** none has `check`, `BaseConfig` and `BaseComponent` have no `_check` and no `_validated`, `BaseSpec` has no
  `prepare` and no `run`, and `NotCheckedError` does not exist
