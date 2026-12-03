## MODIFIED Requirements

### Requirement: Noise processes are not elements
A Wiener process SHALL be the tuple `(label, dimension, covariance)`, which is no component, and an interaction
SHALL bind it through a role that takes noise processes, an argument annotated `WienerProcess` or a role
declared with `role(noise=True)`, where interactions that bind one label share the processes.

#### Scenario: Correlated noise
- **WHEN** an interaction binds a Wiener process `('market', 2, C)` with covariance `C` and two noise laws draw
  its processes
- **THEN** the increments over a step `h` have the covariance `h C`, and the process is a tuple, not a
  `BaseComponent`

### Requirement: The core names mathematics and holds no realization
Every public name and module of `skcomplex.core.components` SHALL be a mathematical, modelling, or engineering term,
and no core name or argument SHALL name a quantity of a field. The core SHALL hold each primitive in its general form,
one class per mathematical operation. Every specific realization and every recipe SHALL live in `skcomplex.systems`,
and the core SHALL import nothing from `skcomplex.systems`.

#### Scenario: Forbidden field terms
- **WHEN** the test suite checks the public names and modules of `skcomplex.core.components` against the reviewed list
  of field terms
- **THEN** none of them contains a field term

#### Scenario: No import of systems
- **WHEN** the import graph of `skcomplex.core.components` is computed
- **THEN** it contains no module of `skcomplex.systems`

#### Scenario: Recipes outside the core
- **WHEN** a user builds a `ChoiceInteraction` with the `'fermi'` rule and a `MatchingInteraction` with
  `rule='stable'`
- **THEN** both come from `skcomplex.systems.general`, built on the core `UpdateLaw` and `pairs`, and no
  field defines either again

### Requirement: Reserved variable names are rejected
Defining an element or agent type SHALL reject a state or parameter whose name is reserved by the component or by the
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

### Requirement: Elements are drawn as their class and values say
An element class SHALL give its default drawing through its private hook `_get_visual`, by default its private class
attribute `_visual`, whose numeric options MAY be expressions of the element's parameters. A group SHALL be drawn as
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

### Requirement: Core packages mirror the system definition
The modelling packages of `skcomplex.core.components` SHALL be `elements`, `interactions`, `spaces`, and `laws`, beside
`skcomplex.core.systems`, each exporting the general components of one kind of building block of a system. A
recipe that serves some fields only SHALL live under `skcomplex.systems`, never in a modelling package.

#### Scenario: Components by kind
- **WHEN** a user imports `System`, `Element`, `Interaction`, `LatticeSpace`, and `UpdateLaw`
- **THEN** they come from `core.systems`, `core.components.elements`, `core.components.interactions`,
  `core.components.spaces`, and `core.components.laws`

### Requirement: Every element derives from one base
Elements and groups SHALL derive from `BaseElement`, which holds a label, declares states, parameters, and roles, and
returns laws. A modeller SHALL define a type of element by subclassing `Element`.

#### Scenario: Hierarchy
- **WHEN** a user checks `Element`, a group `Element(..., size=N)`, and a field `Element(..., space=...)` against
  `BaseElement`
- **THEN** each is a `BaseElement`, and `System` and `BaseInteraction` are not

### Requirement: Hamiltonian interactions generate rate laws
`HamiltonianInteraction` SHALL derive Hamilton's equations symbolically from a function of canonical coordinates and
momenta, states of order 1 that are real or angles, as one `RateLaw` per coordinate and per momentum. The Hamiltonians
of separate interactions on one state SHALL sum. A misuse SHALL raise `ValidationError` naming the state.

#### Scenario: Oscillator from a Hamiltonian
- **WHEN** an element with states `q` and `p` takes `HamiltonianInteraction` with `H = p^2 / (2 m) + k q^2 / 2`
- **THEN** its laws are `RateLaw(q, p / m)` and `RateLaw(p, -k q)`

#### Scenario: Coupling Hamiltonians sum
- **WHEN** two oscillators each take their own `HamiltonianInteraction`, and a third interaction binds both with the
  Hamiltonian `c (q1 - q2)^2 / 2`
- **THEN** the rate of `p1` is `-k q1 - c (q1 - q2)`, the sum of the terms of the two interactions

#### Scenario: Coordinate without a momentum
- **WHEN** a `HamiltonianInteraction` lists two coordinates and one momentum
- **THEN** `prepare` raises `ValidationError` whose message names the unpaired coordinate

#### Scenario: Coordinate of order 2
- **WHEN** a `HamiltonianInteraction` names a coordinate whose second derivative another law gives a rate
- **THEN** the compiler's report holds one error at the path of the interaction that names the state and gives the fix
  of a coordinate of order 1 or `EulerLagrangeInteraction`

### Requirement: Core interactions are distinct operations
The interactions of the core SHALL be `BaseInteraction` and `Interaction` alone. Interactions that generate laws from
one function, such as gradient flows and Hamiltonian or Lagrangian mechanics, SHALL live in the systems packages that
use them, since a law written in Sage gives them in one line. No core interaction SHALL only wrap one law or fix one
binding.

#### Scenario: No parametrised copy
- **WHEN** the classes of `skcomplex.core.components.interactions` are listed
- **THEN** none is a subclass that only fixes the rate, the flux, the guard, or the map function of another core class,
  and a rate, a jump, a map, a pair, or a neighbour coupling is an `Interaction` with that law or binding

#### Scenario: Specific form without a realization
- **WHEN** a mathematics system needs an Ornstein-Uhlenbeck control or a graph diffusion
- **THEN** it writes an `Interaction` whose law is `RateLaw` with `(goal - x) / time` or `D laplacian(u)`, with no class
  of its own

### Requirement: Systems nest as components
A system SHALL hold nested systems among its components, and a nested system SHALL itself be a component, so systems
nest to any depth. An interaction SHALL refer to a component of a nested system by a slash path relative to the system
that holds the interaction. Two direct children of a system with the same label SHALL be reported by validation.

#### Scenario: Interaction across nested systems
- **WHEN** a parent system holds a predation interaction between `forest/foxes` and `meadow/rabbits`
- **THEN** the compiled system couples the fox count of the forest system to the rabbit count of the meadow system

#### Scenario: Duplicate labels
- **WHEN** two direct children of a system share a label
- **THEN** validation reports one issue whose path is the system and whose message names the duplicated label

#### Scenario: A system is a component
- **WHEN** a user checks whether a `System` instance is an instance of `BaseComponent`
- **THEN** the check is true, the instance is an instance of `BaseSystem`, and it is not an instance of `BaseElement`

### Requirement: Components are defined without subclassing
`Element(label, values={...})` SHALL define an element from data, and
`Interaction(label, roles={...}, params={...}, laws=callable)` SHALL define an interaction from a function that returns
its laws, and both SHALL behave like subclassed components in members, cloning, and parameters. The laws of a one-off
interaction SHALL read every entry of `params` as a parameter `s.<name>`, as the laws of a subclass read its arguments,
and a system SHALL list the entry as `<interaction label>__<name>` in `get_params` and `set_params`.

#### Scenario: One-off growth system
- **WHEN** a user builds an element from data with a value `n` and an interaction with one role and a rate law, without
  writing a class
- **THEN** the system prepares and simulates exactly like the same system written with classes

#### Scenario: Defined types form groups
- **WHEN** a user creates an element from data with `n_members=100`
- **THEN** it prepares once for its 100 members, and its parameters appear in the nested parameters of the system

#### Scenario: Model parameters of a one-off interaction
- **WHEN** a user builds `Interaction('growth', roles={'target': 'fish'}, params={'r': 0.5}, laws=...)` whose law reads
  `s.r`, and calls `set_params(growth__r=1.0)` on its system
- **THEN** the rate law holds the parameter `growth.r`, and the next run grows the fish at the rate 1.0

## ADDED Requirements

### Requirement: Model parameters live on interactions
Every system of the library SHALL hold its model parameters on its interactions, as the `params` of a one-off
interaction or the arguments of an interaction class, and its elements SHALL hold only states. This SHALL hold for
the systems built on the general recipes, for agent models and for parameters that observables read.

#### Scenario: Parameters of a recipe system
- **WHEN** a user builds a system on `DynamicalSystem` with a model parameter `r`
- **THEN** `get_params()` lists it under the label of the interaction the recipe builds, and no element of the system
  holds `r`

#### Scenario: Parameter read by an observable
- **WHEN** an observable of a system reads a model parameter
- **THEN** it reads the parameter from its interaction, and `set_params` on the nested name of the interaction changes
  the observed value of the next run

#### Scenario: Parameter read by an agent rule
- **WHEN** a rule of an agent model reads a model parameter
- **THEN** it reads it with `system.get_parameter(name)` from the interaction that holds it

### Requirement: Values per member and shared values live on one interaction
A fixed value per member, such as a mass or a natural frequency, SHALL be a `PerMember` parameter of an interaction.
A value that several interactions read SHALL live on one of them, and the others SHALL read it as
`s.<interaction>.<name>`.

#### Scenario: Value per member
- **WHEN** a system gives each oscillator its own natural frequency
- **THEN** the frequencies are one `PerMember` parameter of an interaction, `set_params` changes them, and no element
  holds them

#### Scenario: Shared value
- **WHEN** two interactions of a system read the same model parameter
- **THEN** `get_params()` lists it once, and `set_params` on that name changes what both interactions read

### Requirement: Parameters are read through one route
The library SHALL read the parameters of a component through `get_params` or its private engine counterpart, and SHALL
NOT read them with `getattr` by a computed name.

#### Scenario: Convention check
- **WHEN** the convention checks run over the library
- **THEN** they report every `getattr` with a computed name on a component of the library
