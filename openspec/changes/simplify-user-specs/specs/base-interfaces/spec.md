## RENAMED Requirements

- FROM: `### Requirement: Surrogates are analysis functions`
- TO: `### Requirement: Surrogates are identified by an experiment`

## MODIFIED Requirements

### Requirement: Values carry fields and validate when prepared
A public value outside the systems SHALL be a class only when it has behaviour, is a law or a law operand, belongs
to the contract of solvers, backends and observers, or is a returned result. A variant SHALL be a string option of
its owner, a group of values SHALL be plain parameters, a tuple or a dict, and the owner SHALL check them in `_check`
when it is prepared. A remaining value SHALL be a frozen `BaseSpec` named with the suffix `Spec`.

#### Scenario: Invalid law
- **WHEN** a component returns a `RateLaw` whose value is a NumPy array, and the system is prepared
- **THEN** the law is created without error, and preparing raises an error that names the component and the law

#### Scenario: Terms by value
- **WHEN** a law kind is pickled and loaded in another process
- **THEN** it equals the registered kind with `==`

#### Scenario: Unknown option
- **WHEN** an owner that took a variant spec is given an unknown string for that option and is prepared
- **THEN** a `ValidationError` names the owner, the option and its allowed values

### Requirement: Systems form a class hierarchy
`BaseSystem` SHALL be the base of every system: it SHALL hold `prepare`, `run`, `get_tags()` derived from the
components, nesting, and the passing of model parameters down to the components. `System(BaseSystem)` SHALL
be the generic composite of elements, interactions, and nested systems. A class SHALL NOT be chosen by mathematical
form, which the tags give.

#### Scenario: Generic composite
- **WHEN** a user builds `System(elements=[...], interactions=[...])`
- **THEN** it is a `BaseSystem`, and its tags come from its components

### Requirement: General systems enter the core only when fields share them
The core SHALL hold only the systems that are building blocks: `BaseSystem`, the base of every system, and
`System`, the composite of elements, interactions, and nested systems that the engine flattens. A general
system that builds a `System` from core components, such as `ReactionNetworkSystem`, is a recipe. It SHALL be
named after its mathematics, never after a field quantity, and SHALL live in a subpackage of
`skcomplex.systems.general` when systems of two fields share its structure, or in the `common` package of one field
otherwise. A ready-made system SHALL subclass only `BaseSystem`, general systems of `skcomplex.systems.general`, or
systems of its own field.

#### Scenario: Shared structure
- **WHEN** an epidemic model and a chemical kinetics model both build species and reactions with product propensities
- **THEN** both subclass `ReactionNetworkSystem` of `skcomplex.systems.general.reactions`, and neither imports the
  other's field

#### Scenario: Import a general system
- **WHEN** a user imports `ReactionNetworkSystem` from `skcomplex.systems.general.reactions`
- **THEN** the import succeeds, and the class is a subclass of `BaseSystem` from `skcomplex.core.systems`

#### Scenario: The core holds no general system
- **WHEN** a user lists `skcomplex.core.systems`
- **THEN** it exports `BaseSystem` and `System`, and importing `ReactionNetworkSystem` from it
  fails with `ImportError`

### Requirement: Values live beside the classes that use them
No specs package SHALL exist. A value that users build or read SHALL live in the package of the class that uses it, the
only declaration SHALL be `RoleSpec`, exported from `skcomplex.core.components`, with the role type `Role` of
`skcomplex.core.types`, and no class SHALL declare
the states or parameters of an element, which its laws decide. Engine records SHALL be private dataclasses beside the
code that uses them.

#### Scenario: The declarations
- **WHEN** a user imports `RoleSpec` from `skcomplex.core.components` and `Role` from `skcomplex.core.types`
- **THEN** both imports succeed, and importing `skcomplex.core.specs` fails

#### Scenario: No engine record in the public API
- **WHEN** a test lists the public classes of `skcomplex.core`
- **THEN** no engine record, such as the lowered functions, the draw log, or the event records of a run, is among
  them, and every public class that ends with `Spec` is a value that a system, a test, or a document builds or reads

### Requirement: Surrogates are identified by an experiment
A surrogate SHALL be identified by the experiment `identify` of `skcomplex.core.experiments`, whose `method` is
`'sindy'`, `'dmd'`, or `'reservoir'` and whose `method_params` holds the settings of the method. It SHALL return a
dict, as `cross_validate` does, that holds the identified `system`, ready to `prepare` and `simulate`, the fitted values
of the method, and a `score_<name>` entry per metric of `scoring`.

#### Scenario: Prepare and run
- **WHEN** a user calls `identify` on the series of a Lotka-Volterra run
- **THEN** `result['system']` prepares and simulates like a hand-written system, and `result['score_r2']` is a number

### Requirement: Ready-made systems are classes with model parameters
Every ready-made system SHALL be a class deriving from `BaseSystem`, whose constructor only stores the model's own
parameters, and whose private `_build_system` returns the `System` of its components. `BaseSystem._prepare` SHALL call
`_build_system`, apply the observables, the solver, and the backend of the ready-made system to the built `System`,
prepare it, and set `system_`, `states_`, `parameters_`, `equations_`, `form_`, `solver_`, and `backend_`, so no
ready-made system writes `prepare` or sets `system_` itself. `get_params`, `set_params`, and `clone` SHALL work on the
model parameters.

#### Scenario: Changing a model parameter
- **WHEN** a user calls `SIRSystem(beta=0.3).set_params(beta=0.5).prepare().simulate(until=10)`
- **THEN** the run uses the infection rate 0.5, and `get_params()` returns `beta=0.5`

#### Scenario: A user system class
- **WHEN** a user writes a `BaseSystem` subclass whose `_build_system` returns `System(self.label, elements=[...],
  interactions=[...])`, and prepares it with `solver='scipy_ode'`
- **THEN** `system_` is the prepared `System`, its solver is the SciPy solver, and `states_` names the states of its
  elements

### Requirement: Public methods call the hooks subclasses implement
A base SHALL define each public method once, and a subclass SHALL implement the private hook the method calls, as
`BaseSearchCV.fit` calls `_run_search` in scikit-learn. An interaction SHALL implement `_prepare`, which sets `laws_`,
and a ready-made system SHALL implement `_build_system`, which returns the `System` that `prepare` keeps as `system_`.

#### Scenario: A user interaction
- **WHEN** a user writes an interaction whose `_prepare` sets `laws_`
- **THEN** preparing the interaction against a namespace sets `laws_`, and preparing a system with it compiles them

## ADDED Requirements

### Requirement: Public specs have behaviour
Every public class of `skcomplex` whose name ends with `Spec` SHALL define a public method or property of its own
besides reading its fields, be a law or a law operand that stands in a field of a law where a symbol or an
expression goes, such as `CallSpec`, or be part of the contract of solvers, backends and observers. Every value a
trajectory or a public method returns to users SHALL be a frozen `*Result`.

#### Scenario: No record specs
- **WHEN** a test lists the public classes of `skcomplex` that end with `Spec`, leaving out the law operands and the
  contract of solvers, backends and observers
- **THEN** each defines a public method or property of its own or derives from `BaseLaw`

#### Scenario: Trajectory results
- **WHEN** `get_network` of a run of `IsingSystem(5)` is called
- **THEN** it returns a `NetworkSnapshotResult` with the nodes and the edges

#### Scenario: Requirements result
- **WHEN** `get_requirements()` of `UpdateLaw` and of an interaction is called
- **THEN** both return a `RequirementsResult`, whose `roles` are empty for the law

### Requirement: Callbacks receive plain arguments
A function the user passes to the library SHALL receive plain arguments, not a record.

#### Scenario: Callback arguments
- **WHEN** `LammpsSolver(fixes={DampingInteraction: command})` runs a damped gas
- **THEN** `command` is called with the keyword arguments `name`, `group`, `value`, `mass` and `seed`
