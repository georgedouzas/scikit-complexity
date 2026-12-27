## RENAMED Requirements

- FROM: `### Requirement: Elements declare typed state and parameters`
- TO: `### Requirement: Elements declare typed state and constants`

- FROM: `### Requirement: Adaptive parameters change under laws`
- TO: `### Requirement: Adaptive constants change under laws`

- FROM: `### Requirement: States and parameters follow from the laws`
- TO: `### Requirement: States and constants follow from the laws`

- FROM: `### Requirement: Interactions own the parameters of their relation`
- TO: `### Requirement: Interactions own the constants of their relation`

- FROM: `### Requirement: Systems expose the parameters of their parts by nested names`
- TO: `### Requirement: Systems expose the params of their parts by nested names`

- FROM: `### Requirement: Model parameters live on interactions`
- TO: `### Requirement: Model constants live on interactions`

- FROM: `### Requirement: Parameters are read through one route`
- TO: `### Requirement: Params are read through one route`

- FROM: `### Requirement: One-off interactions read their params as parameters`
- TO: `### Requirement: One-off interactions read their constants by name`

## MODIFIED Requirements

### Requirement: Elements declare typed state and constants
An element SHALL be a plain class whose constructor stores its values unmodified, with no declaration of states or
constants. The kind of a value SHALL come from its Python type hint or its value, and a constraint SHALL be written as
the allowed values in `Annotated`, only where one is needed.

#### Scenario: Element stores its arguments
- **WHEN** a user creates a population element with label `rabbits` and initial count 40
- **THEN** the element exposes `label == 'rabbits'` and `n == 40`

#### Scenario: Invalid value is rejected at compile time
- **WHEN** a system contains an element whose positive constant is set to a negative number and it is prepared
- **THEN** a named validation error is raised that names the element, the variable, and the domain

#### Scenario: Velocity as a derivative
- **WHEN** a particle with the values `x` and `m` falls under a gravity interaction whose law gives `x.diff(t, 2)`
- **THEN** a run moves `x` with the acceleration `-g`, and the trajectory holds `ball.x` and `ball.x'`

### Requirement: Interactions bind elements through roles
An interaction type SHALL declare named roles and constants, and an interaction instance SHALL bind each role to an
element label of its system, or a variadic role to a sequence of element paths and group member references.

#### Scenario: Role refers to an unknown element
- **WHEN** a system contains an interaction whose role names a label that no element in reach has
- **THEN** compiling the system raises a named error that names the interaction, the role, and the label

#### Scenario: Variadic entry refers to a missing member
- **WHEN** a variadic role holds the member reference `nodes[12]` and the group `nodes` has 10 members
- **THEN** compiling the system raises a named role error that names the interaction, the role, the entry, and the
  group size

### Requirement: Variadic roles bind sequences of elements
A role declared variadic SHALL bind any number of element paths or group member references in order, laws SHALL read
it as a sequence of namespaces of that length, and a constant declared per entry of the role SHALL hold one value per
entry, each addressed by path and index. A variadic role SHALL give one law the whole sequence, where an element set
bound to an ordinary role applies the laws once per element.

#### Scenario: Sum over a variable number of inputs
- **WHEN** an interaction whose variadic role binds the elements `a`, `b`, and `c` updates `target.x` to the sum of
  `x` over its inputs
- **THEN** one step sets `target.x` to `a.x + b.x + c.x`

#### Scenario: Member reference
- **WHEN** a variadic role binds the entries `hub` and `nodes[3]`
- **THEN** the second namespace reads the states of member 3 of the group `nodes`

#### Scenario: Per-entry parameter with the wrong length
- **WHEN** a variadic role binds 3 entries and its per-entry weights hold 2 values
- **THEN** compiling the system raises a named validation error that names the interaction, the constant, and both
  lengths

#### Scenario: Live per-entry parameter
- **WHEN** a user updates the constant `regulation.weights[1]` of a running simulation
- **THEN** the next step uses the new weight for the second entry only

### Requirement: Reserved variable names are rejected
Defining an element or agent type SHALL reject a state or constant whose name is reserved by the component or by the
views rules read it through, with a named label error raised when the type is created. The name `visual` is no longer
reserved, since the drawing of a class is private.

#### Scenario: State named visual
- **WHEN** a user defines an element type with a state named `visual`
- **THEN** the type is created, since `visual` is no longer a reserved name

#### Scenario: State named label
- **WHEN** a user defines an element type with a state named `label`
- **THEN** a named label error is raised that names the state and lists the reserved names

#### Scenario: Agent state named location
- **WHEN** a user defines an agent type with a state named `location` or `alive`
- **THEN** a named label error is raised that names the state and lists the reserved names

### Requirement: Jump increments are numbers
A jump law SHALL take a number as the increment of every state it changes, and SHALL raise a named validation error
that names the state and the increment when an increment holds a symbol.

#### Scenario: Parameter as increment
- **WHEN** a jump of an element states the increment of its count `n` as its constant `k`
- **THEN** compiling raises a named validation error that names `n` and `k` and asks for a number, not a `TypeError`

### Requirement: Observables pickle
An observable SHALL raise a named validation error when it is created with an expression or a reduction that cannot
be pickled, naming the observable and asking for a module-level function or a symbolic expression. Every system built
from valid observables SHALL pickle before it is prepared. A prepared system holds generated code, so it SHALL cross to
another process as an unprepared clone with the same constants.

#### Scenario: Lambda observable
- **WHEN** a user creates an observable `total` whose expression is a lambda
- **THEN** a named validation error is raised at once that names `total`

#### Scenario: Module-level function
- **WHEN** a system declares an observable whose expression is a module-level function
- **THEN** the system pickles and the restored system records the same observable values

### Requirement: Adaptive constants change under laws
A constant declared `adaptive=True` SHALL be changeable by laws of its own component or of interactions bound to it.
It SHALL be recorded in trajectories like a state, and it SHALL remain settable as a constant before a run.

#### Scenario: Policy rule
- **WHEN** an element raises an adaptive rate constant of another component whenever an expression exceeds a target
- **THEN** the constant changes in the trajectory only at steps where the expression exceeds the target

### Requirement: Every element derives from one base
Elements and groups SHALL derive from `BaseElement`, which holds a label, declares states, constants, and roles, and
returns laws. A modeller SHALL define a type of element by subclassing `Element`.

#### Scenario: Hierarchy
- **WHEN** a user checks `Element`, a group `Element(..., size=N)`, and a field `Element(..., space=...)` against
  `BaseElement`
- **THEN** each is a `BaseElement`, and `System` and `BaseInteraction` are not

### Requirement: States and constants follow from the laws
A value of an element that some law changes SHALL be a state, and a value that no law changes SHALL be a constant,
decided by `prepare` from the laws of the system.

#### Scenario: A particle at rest
- **WHEN** a system holds a particle with the values `x` and `m` and no interaction
- **THEN** preparing it finds no state, and `constants_` lists `ball.x` and `ball.m`

#### Scenario: A particle under gravity
- **WHEN** the system adds a gravity interaction whose law is `DynamicLaw(target=x.diff(t, 2), rate=-g)`
- **THEN** `states_` lists `ball.x` and `ball.x'`, and `constants_` lists `ball.m` and `gravity.g`

### Requirement: Prepared systems expose what they learned
After `prepare`, a system SHALL expose `states_`, the names of the values its laws change with their derivatives and
lags, `constants_`, the names of the values no law changes, `equations_`, one readable equation per state, `form_`,
the kind of problem the laws make, and `solver_` and `backend_`, the resolved runners. The compiled problem SHALL be
private.

#### Scenario: A damped spring
- **WHEN** a user prepares a particle under gravity and a damped spring
- **THEN** `form_` is the ordinary differential equations, `equations_` maps `ball.x` to `ball.x'` and `ball.x'` to
  the sum of the forces over the mass, and `solver_` is the default ODE solver

#### Scenario: Readable reductions
- **WHEN** a user prepares a consensus whose rate sums the differences to the neighbours on a network
- **THEN** `equations_` writes the sum as `neighbors(...)` of the states it reads, and names no internal symbol

### Requirement: Interactions own the constants of their relation
A constant that describes the relation between elements or between an element and its surroundings SHALL belong to
the interaction, and an element SHALL hold only the constants that describe that element alone.

#### Scenario: Gravity on a particle
- **WHEN** a user models a particle falling under gravity
- **THEN** the gravitational acceleration is a constant of the gravity interaction, and the particle holds its
  position, its velocity, and its mass

### Requirement: Systems expose the params of their parts by nested names
`System.get_params()` SHALL list the params of every element, interaction, space, and nested system under the name
`<label>__<param>`, nested systems adding their label in front, and `set_params` SHALL accept the same names, as a
scikit-learn `Pipeline` does.

#### Scenario: Tuning a part
- **WHEN** a user calls `system.set_params(gravity__g=1.62)` on a system with an interaction labelled `gravity`
- **THEN** the interaction's `g` is 1.62, and `system.get_params()['gravity__g']` returns 1.62

#### Scenario: An unknown nested name
- **WHEN** a user calls `system.set_params(gravity__mass=2.0)` and the interaction has no `mass`
- **THEN** a `ValidationError` names `gravity`, `mass`, and the params the interaction has

### Requirement: One element class makes one member, many members, or one member per site
An element class SHALL create N members when given `n_members=N`, and one member per site when given `space=`, with
per-member values given as an array whose first dimension is the number of members or as one shared value. Creating
members SHALL reject at once a number of members below one, an unknown value name, and an array of the wrong length.
`n_members` and `space` SHALL be reserved names that no state or constant takes.

#### Scenario: Members with per-member positions
- **WHEN** a user creates `Particle('gas', n_members=1000, x=positions)` with an array of 1000 two-dimensional positions
- **THEN** the element has 1000 members, and its state `x` has shape `(1000, 2)`

#### Scenario: Wrong number of values
- **WHEN** a user gives 999 positions to an element of 1000 members
- **THEN** creating it raises a named error that names the element, the variable, and both sizes

#### Scenario: One member per site
- **WHEN** a user creates `Temperature('T', space=CellComplexSpace(...))`
- **THEN** the element has one member at every site of the mesh

#### Scenario: A reserved name
- **WHEN** an element class stores a quantity of its own under the name `n_members`, such as the half side of a table
- **THEN** preparing it raises a named error that names `n_members` and the reserved names `label`, `n_members`,
  `space`, and `values`

### Requirement: Components are prepared against their context
Elements, interactions, spaces, neighbourhoods, and systems SHALL derive from `BaseComponent`, which gives `label`,
constants, cloning, tags, and `prepare(context)`, and no `run`. An interaction SHALL implement `_prepare` against the
namespace of the elements its roles bind and set `laws_`, and the engine SHALL prepare a clone of it for every binding.
Laws SHALL be written as scikit-learn estimators with no `prepare`, and systems SHALL also have `simulate`.

#### Scenario: An interaction learns its laws
- **WHEN** a user prepares a gravity interaction against a namespace with the symbol `x` of its target
- **THEN** `laws_` holds `DynamicLaw(target=x.diff(t, 2), rate=-g)`, and the interaction has no `run`

#### Scenario: The user's interaction stays unchanged
- **WHEN** a user prepares a system that binds one interaction object to two groups
- **THEN** the engine prepares a clone per binding, and the user's interaction has no `laws_`

#### Scenario: A system is prepared and simulated
- **WHEN** a user calls `system.prepare().simulate(horizon=10)`
- **THEN** the call returns a trajectory up to time 10

### Requirement: A system is parts, a space, a solver, and a backend
A system SHALL be defined by its label, its elements, its interactions, its nested systems, its space, its solver, and
its backend, and by nothing else. Its time SHALL be inferred from the kinds of its laws. Observers, observables, initial
states, and random states SHALL be arguments of `simulate`.

#### Scenario: A system with its settings
- **WHEN** a user builds `System(elements=[rabbits, foxes], interactions=[predation], solver=GillespieSolver())`
- **THEN** the system prepares and simulates with the Gillespie solver, and its params list `solver` and the nested
  params of its parts

#### Scenario: Other execution arguments are rejected
- **WHEN** a user passes `observers=` or `time=` to `System`
- **THEN** a `TypeError` is raised as for any unknown argument

### Requirement: Laws are values that interactions state
A law SHALL be written as a scikit-learn estimator whose params are its keyword-only fields, among them a label
that solvers and trajectories name it by, with no `prepare` or `run`, and the components SHALL be elements,
interactions, spaces, and systems.

#### Scenario: A law is no component
- **WHEN** a test lists the public classes of `skcomplex.components` that derive from `BaseComponent`
- **THEN** none is a law

### Requirement: Elements are drawn as their class and values say
An element class SHALL give its default drawing through its private hook `_get_visual`, by default its private class
attribute `_visual`, whose numeric options MAY be expressions of the element's constants. A group SHALL be drawn as
its prepared member, or as its space when the space cannot show that drawing. A visualisation observer SHALL draw
chosen elements otherwise by path.

#### Scenario: A radius from a parameter
- **WHEN** a group of cells whose class is drawn with `{'radius': 'R_0 / 2'}` is prepared with `R_0 = 2.0`
- **THEN** the cells are drawn as points of radius 1.0

#### Scenario: A drawing the space cannot show
- **WHEN** a group whose class is drawn as an image lives on the nodes of a graph
- **THEN** it is drawn as the sites of the graph

#### Scenario: A drawing chosen at the run
- **WHEN** a user simulates with `RerunObserver(visuals={'oscillators': ('sites', {'states': ['theta']})})`
- **THEN** the oscillators are drawn as sites, whatever their class says

### Requirement: Model constants live on interactions
Every system of the gallery SHALL hold its model constants on its interactions, as the `constants` of a one-off
interaction or the arguments of an interaction class, and its elements SHALL hold only states. This SHALL hold for
the systems built on the general recipes, for agent models and for constants that observables read.

#### Scenario: Parameters of a recipe system
- **WHEN** a user builds a system on `DynamicalSystem` of `shared.general.dynamics` with a model constant `r`
- **THEN** `get_params()` lists it under the label of the interaction the recipe builds, and no element of the system
  holds `r`

#### Scenario: Parameter read by an observable
- **WHEN** an observable of a system reads a model constant
- **THEN** it reads the constant from its interaction, and `set_params` on the nested name of the interaction changes
  the observed value of the next run

#### Scenario: Parameter read by an agent rule
- **WHEN** a rule of an agent model reads a model constant
- **THEN** it reads it with `system.get_constant(name)` from the interaction that holds it

### Requirement: Values per member and shared values live on one interaction
A fixed value per member, such as a mass or a natural frequency, SHALL be a `PerMember` constant of an interaction.
A value that several interactions read SHALL live on one of them, and the others SHALL read it as
`s.<interaction>.<name>`.

#### Scenario: Value per member
- **WHEN** a system gives each oscillator its own natural frequency
- **THEN** the frequencies are one `PerMember` constant of an interaction, `set_params` changes them, and no element
  holds them

#### Scenario: Shared value
- **WHEN** two interactions of a system read the same model constant
- **THEN** `get_params()` lists it once, and `set_params` on that name changes what both interactions read

### Requirement: Params are read through one route
The library SHALL read the params of a component through `get_params` or its private engine counterpart, and SHALL
NOT read them with `getattr` by a computed name.

#### Scenario: Convention check
- **WHEN** the convention checks run over the library
- **THEN** they report every `getattr` with a computed name on a component of the library

### Requirement: Elements and interactions are defined from data
`Element(label, values={...})` SHALL define an element from data, and
`Interaction(label, roles={...}, constants={...}, laws=callable)` SHALL define an interaction from a function that
returns its laws, and both SHALL behave like subclassed components in members, cloning, and params.

#### Scenario: One-off growth system
- **WHEN** a user builds an element from data with a value `n` and an interaction with one role and a rate law, without
  writing a class
- **THEN** the system prepares and simulates exactly like the same system written with classes

#### Scenario: Defined types form groups
- **WHEN** a user creates an element from data with `n_members=100`
- **THEN** it prepares once for its 100 members, and its params appear in the nested params of the system

### Requirement: One-off interactions read their constants by name
The laws of a one-off interaction SHALL read every entry of `constants` as a constant `s.<name>`, as the laws of a
subclass read its arguments, and a system SHALL list the entry as `<interaction label>__<name>` in `get_params` and
`set_params`.

#### Scenario: Model parameters of a one-off interaction
- **WHEN** a user builds `Interaction('growth', roles={'target': 'fish'}, constants={'r': 0.5}, laws=...)` whose law
  reads `s.r`, and calls `set_params(growth__r=1.0)` on its system
- **THEN** the rate law holds the constant `growth.r`, and the next run grows the fish at the rate 1.0
