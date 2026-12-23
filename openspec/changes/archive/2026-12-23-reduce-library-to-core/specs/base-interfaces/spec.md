## MODIFIED Requirements

### Requirement: Behaviour is named, not magic
No class of `skcomplex` SHALL define a magic method except `__init__` and the arithmetic of
the quantum operators. Collections SHALL be read with named methods and properties, the symbol namespace of laws
SHALL store its symbols as plain attributes, and an agent rule SHALL read and set states through the properties of a
view class generated per group.

#### Scenario: Magic methods
- **WHEN** every class of `skcomplex` is listed with the magic methods it defines itself
- **THEN** none defines one besides `__init__` and the quantum operator arithmetic

#### Scenario: Reading a trajectory
- **WHEN** a user runs a Lotka-Volterra system and reads `trajectory.values('prey.n')`
- **THEN** the values of every frame return, and `trajectory['prey.n']` raises `TypeError`

#### Scenario: Unknown symbol
- **WHEN** a law reads `s.rabit` in a component that declares `rabbit`
- **THEN** Python raises `AttributeError`, which suggests `rabbit`

#### Scenario: Agent views
- **WHEN** a rule sets `agent.food += 1` and reads `agent.wealth` of an agent whose group declares no `wealth`
- **THEN** the state changes, and reading `wealth` raises Python's own `AttributeError`

#### Scenario: Designs combine by name
- **WHEN** a user combines a grid design and a rows design with `product`
- **THEN** the result runs every combination of their rows

### Requirement: Surrogates are identified by an experiment
A surrogate SHALL be identified by the experiment `identify` of `skcomplex.experiments`, whose `method` is
`'sindy'`, `'dmd'`, or `'reservoir'` and whose `method_params` holds the settings of the method. It SHALL return a
dict, as `cross_validate` does, that holds the identified `system`, ready to `prepare` and `simulate`, the fitted values
of the method, and a `score_<name>` entry per metric of `scoring`.

#### Scenario: Prepare and run
- **WHEN** a user calls `identify` on the series of a Lotka-Volterra run
- **THEN** `result['system']` prepares and simulates like a hand-written system, and `result['score_r2']` is a number

### Requirement: The runtime reads problems through their base
The runtime, the visuals, and the analyses SHALL read a problem only through the fields and readers of
`BaseProblem`, without `getattr` fallbacks, and the engine SHALL call no method of a problem subclass.

#### Scenario: Quantum run through the base
- **WHEN** a quantum system is simulated, recorded, and shown in Rerun
- **THEN** the run succeeds, and no module of `skcomplex.engine` reads a quantum problem's own methods

### Requirement: Enums and protocols live in their modules
Every enum of the core SHALL live in the `enums` module of the lowest layer that reads it, `skcomplex.enums` or
`skcomplex.engine.enums`. Every type alias and protocol SHALL live in the `types` module of its layer, and every
protocol SHALL end in `Protocol`.

#### Scenario: Kinds from enums
- **WHEN** a user imports `NoiseKind`, `OrderKind`, and `FormKind` from `skcomplex.enums`, and
  `AgentViewProtocol` from `skcomplex.components.types`
- **THEN** every import succeeds, and no module of the core outside an `enums` module defines an enum, and none
  outside a `types` module defines a protocol

### Requirement: Estimators are the components and the engine
The estimators of the library SHALL be the systems, which are prepared and simulated, and the engine classes, which
are prepared and run. Elements, interactions, spaces, and neighbourhoods SHALL be components that a system prepares,
with no `run` and no `simulate`. Experiments and calibration SHALL be functions.

#### Scenario: Listing estimators
- **WHEN** a test lists the public classes of `skcomplex` that have `simulate` or `run`
- **THEN** every one is a system or an engine class, and none is an element, an interaction, or an experiment

### Requirement: Ready-made systems are classes with model parameters
Every system class besides `System` SHALL derive from `BaseSystem`, whose constructor only stores the model's own
parameters and its settings, and whose private `_build_system` returns the `System` of its components.
`BaseSystem._prepare` SHALL build, configure, and prepare that `System` and set `system_` and the attributes it
derives, so no system class writes `prepare` or sets `system_` itself. `get_params`, `set_params`, and `clone`
SHALL work on the model parameters and the settings.

#### Scenario: Changing a model parameter
- **WHEN** a user builds an SIR system class from three elements and jump laws with `beta=0.3`, and calls
  `set_params(beta=0.5).prepare().simulate(horizon=10)` on it
- **THEN** the run uses the infection rate 0.5, and `get_params()` returns `beta=0.5`

#### Scenario: Preparing a ready-made system
- **WHEN** a user calls `prepare` on an instance of a system class
- **THEN** `BaseSystem._prepare` calls `_build_system`, applies the observables, the solver, and the backend of the
  system class to the built `System`, prepares it, and sets `system_`, `states_`, `parameters_`, `equations_`,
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
  have `prepare` and the parameter methods

### Requirement: Public methods call the hooks subclasses implement
A base SHALL define each public method once, and a subclass SHALL implement the private hook the method calls, as
`BaseSearchCV.fit` calls `_run_search` in scikit-learn. An interaction SHALL implement `_prepare`, which sets `laws_`,
and a system class SHALL implement `_build_system`, which returns the `System` that `prepare` keeps as `system_`.

#### Scenario: A user interaction
- **WHEN** a user writes an interaction whose `_prepare` sets `laws_`
- **THEN** preparing the interaction against a namespace sets `laws_`, and preparing a system with it compiles them

### Requirement: Engine bases share prepare and run
Every base of an engine class SHALL derive from `BaseConfig` in `skcomplex.base`, which defines `prepare(context)`
and `run(input, final=False)` and calls the abstract hooks `_prepare` and `_run`. `BaseSystem` SHALL define `prepare`
and `simulate`. `BaseComponent` SHALL give parameters, cloning, tags, and `prepare`, and no `run`. No public `check`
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
the states or parameters of an element, which its laws decide. Engine records SHALL be private dataclasses beside the
code that uses them.

#### Scenario: The declarations
- **WHEN** a user imports `RoleSpec` from `skcomplex.components` and `Role` from `skcomplex.types`
- **THEN** both imports succeed, and importing `skcomplex.specs` fails

#### Scenario: No engine record in the public API
- **WHEN** a test lists the public classes of `skcomplex`
- **THEN** no engine record, such as the lowered functions, the draw log, or the event records of a run, is among
  them, and every public class that ends with `Spec` is a value that a system, a test, or a document builds or reads

### Requirement: Internal records are private and few
Every record that only the library builds and reads SHALL be a private frozen dataclass with no base and no `_check`,
defined in the module that builds or reads it. A record with three fields or fewer, no methods and one reader SHALL
be plain arguments or a tuple instead.

#### Scenario: No trivial records
- **WHEN** a test lists the private dataclasses of `skcomplex`
- **THEN** none has three fields or fewer, no methods and a single reader

#### Scenario: No checks on records
- **WHEN** a test lists the private dataclasses of `skcomplex`
- **THEN** none derives from `BaseSpec` or defines `_check`

### Requirement: Engine records are private except the solver contract
The public names of `skcomplex.engine` SHALL include no record except `BaseProblem`, the problem forms that
solvers receive and the records those forms expose as fields. The `problems` package SHALL hold one module per
problem kind.

#### Scenario: Public names of the engine
- **WHEN** a test lists the public names of every package of `skcomplex.engine` that end with `Spec`
- **THEN** each is `BaseProblem`, a problem form a solver receives, or a record such a form holds as a field

#### Scenario: A solver written outside the library
- **WHEN** a solver written against `BaseSolver` and the public problem forms alone is prepared and run
- **THEN** it reads every field it needs without importing a private name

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
- **WHEN** `get_network` of a run of an Ising system of side 5, built from a lattice space and an update law, is called
- **THEN** it returns a `NetworkSnapshotResult` with the nodes and the edges

#### Scenario: Requirements result
- **WHEN** `get_requirements()` of `UpdateLaw` and of an interaction is called
- **THEN** both return a `RequirementsResult`, whose `roles` are empty for the law

### Requirement: Callbacks receive plain arguments
A function the user passes to the library SHALL receive plain arguments, not a record.

#### Scenario: Callback arguments
- **WHEN** `LammpsSolver(fixes={DampingInteraction: command})` runs a gas damped by a user interaction class
  `DampingInteraction`
- **THEN** `command` is called with the keyword arguments `name`, `group`, `value`, `mass` and `seed`

### Requirement: Settings, history, and query have one place each
A system SHALL take the model and how it is computed in its constructor, the history in `prepare(data)`, and the query
in `simulate(horizon, data)`, as an estimator takes its settings, `fit(X, y)`, and `predict(X)`. No value SHALL be
accepted in two of these places, so the constructor takes no end time or frame spacing and `simulate` takes no start
values.

#### Scenario: Settings of a system
- **WHEN** a user calls `get_params()` on an instance of a system class
- **THEN** it holds the model parameters, `random_state`, `observables`, `invariants`, `bindings`, `learning`,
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
- **WHEN** a user prepares an object, sets a parameter to an invalid value with `set_params`, and prepares it again
- **THEN** the second `prepare` raises an error that names the parameter

#### Scenario: Removed names
- **WHEN** a user lists the attributes of `BaseConfig`, `BaseSpec`, and `BaseComponent`, and the names in
  `skcomplex.errors`
- **THEN** none has `check`, `BaseConfig` and `BaseComponent` have no `_check` and no `_validated`, `BaseSpec` has no
  `prepare` and no `run`, and `NotCheckedError` does not exist

### Requirement: The core holds only building-block systems
The core SHALL hold only the systems that are building blocks: `BaseSystem`, the base of every system, and `System`, the
composite of elements, interactions, and nested systems that the engine flattens. A general system that builds a
`System` from core components, such as `ReactionNetworkSystem`, is a recipe. It SHALL live in the gallery, in a module
of `shared.general` when systems of two fields share its structure, or in a module of `shared.<field>` otherwise.

#### Scenario: Import a general system
- **WHEN** a gallery script imports `ReactionNetworkSystem` from `shared.general.reactions`
- **THEN** the import succeeds, and the class is a subclass of `BaseSystem` from `skcomplex.systems`

#### Scenario: The core holds no general system
- **WHEN** a user lists `skcomplex.systems`
- **THEN** it exports `BaseSystem` and `System`, and importing `ReactionNetworkSystem` from it
  fails with `ImportError`

## REMOVED Requirements

### Requirement: General systems are named after their mathematics
**Reason**: The general systems and the ready-made systems leave the package for the gallery, so the library names and
subclasses no general system.
**Migration**: A general system such as `ReactionNetworkSystem` lives in `shared.general.reactions` of the gallery, and
a gallery script subclasses it there.
