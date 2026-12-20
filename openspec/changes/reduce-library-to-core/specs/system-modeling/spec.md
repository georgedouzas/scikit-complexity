## MODIFIED Requirements

### Requirement: Core packages mirror the system definition
The modelling packages of `skcomplex.components` SHALL be `elements`, `interactions`, `spaces`, and `laws`, beside
`skcomplex.systems`, each exporting the general components of one kind of building block of a system. A
recipe that serves some fields only SHALL live in the gallery, never in a modelling package.

#### Scenario: Components by kind
- **WHEN** a user imports `System`, `Element`, `Interaction`, `LatticeSpace`, and `UpdateLaw`
- **THEN** they come from `systems`, `components.elements`, `components.interactions`,
  `components.spaces`, and `components.laws`

### Requirement: Backends live by their reach
Every backend SHALL live in `skcomplex.engine.backends`, an external simulator SHALL be a solver of
`skcomplex.engine.solvers`, and `compile` and `solvers` SHALL hold no backend.

#### Scenario: Backends in one package
- **WHEN** the test suite lists the backends and the external solvers
- **THEN** `NumpyBackend`, `NumbaBackend`, and `JaxBackend` are defined in `skcomplex.engine.backends`, and
  `MesaSolver` and `LammpsSolver` in `skcomplex.engine.solvers`

### Requirement: Wiener elements declare correlated processes
A Wiener element SHALL declare a number of Wiener processes and an optional constant covariance matrix, the identity
by default. Noise laws of any component SHALL name its processes through a role, and group laws that name one SHALL
share it across all members. Wiener elements SHALL be components of `skcomplex.components`, and their
validation is specified by `system-validation`.

#### Scenario: Covariance reproduced
- **WHEN** two states with zero drift take unit noise from the two processes of a Wiener element with covariance
  `[[1, 0.6], [0.6, 2]]`, over a run of 10 000 unit frames
- **THEN** the sample covariance of their frame increments matches the matrix within 0.1 in every entry

#### Scenario: Perfect correlation
- **WHEN** a Wiener element has covariance `[[1, 1], [1, 1]]` and its two processes drive two states with unit noise
- **THEN** the system compiles, and the two states stay equal at every frame

### Requirement: Core interactions are distinct operations
The interactions of the core SHALL be `BaseInteraction` and `Interaction` alone. Interactions that generate laws from
one function, such as gradient flows and Hamiltonian or Lagrangian mechanics, SHALL live in the gallery code that
uses them, since a law written in Sage gives them in one line. No core interaction SHALL only wrap one law or fix one
binding.

#### Scenario: No parametrised copy
- **WHEN** the classes of `skcomplex.components.interactions` are listed
- **THEN** none is a subclass that only fixes the rate, the flux, the guard, or the map function of another core class,
  and a rate, a jump, a map, a pair, or a neighbour coupling is an `Interaction` with that law or binding

#### Scenario: Specific form without a realization
- **WHEN** a mathematics system needs an Ornstein-Uhlenbeck control or a graph diffusion
- **THEN** it writes an `Interaction` whose law is `RateLaw` with `(goal - x) / time` or `D laplacian(u)`, with no class
  of its own

### Requirement: The core names mathematics and holds no realization
Every public name and module of `skcomplex.components` SHALL be a mathematical, modelling, or engineering term,
and no core name or argument SHALL name a quantity of a field. The core SHALL hold each primitive in its general form,
one class per mathematical operation. Every specific realization and every recipe SHALL live in the gallery,
and the core SHALL import nothing from the gallery.

#### Scenario: Forbidden field terms
- **WHEN** the test suite checks the public names and modules of `skcomplex.components` against the reviewed list
  of field terms
- **THEN** none of them contains a field term

#### Scenario: No import of systems
- **WHEN** the import graph of `skcomplex.components` is computed
- **THEN** it contains no module of the gallery package `shared`

#### Scenario: Recipes outside the core
- **WHEN** a user builds a `ChoiceInteraction` with the `'fermi'` rule and a `MatchingInteraction` with
  `rule='stable'`
- **THEN** both come from `shared.general` of the gallery, built on the core `UpdateLaw` and `pairs`, and no
  field defines either again

### Requirement: The core holds the building blocks of general systems
Every component of the core SHALL be a building block that general systems of several fields are built from. A law that
one field needs SHALL live in the gallery code of that field with the solver that lowers it, built on the public engine
bases, and the engine core SHALL key only on the seven law kinds.

#### Scenario: A field law with its solver
- **WHEN** the gallery script `docs/examples/physics/criticality/plot_sandpile.py` simulates a sandpile with its
  cascade law
- **THEN** the law and its solver live in the gallery, and no module of the core names them

### Requirement: Laws are values that interactions state
A law SHALL be a frozen value with no label, no parameters of its own, and no `prepare` or `run`, and the components
SHALL be elements, interactions, spaces, and systems.

#### Scenario: A law is no component
- **WHEN** a test lists the public classes of `skcomplex.components` that derive from `BaseComponent`
- **THEN** none is a law

### Requirement: The core holds general spaces and neighbourhoods
The spaces of the core SHALL be the lattice, network, continuous, phase, and cell complex spaces, a mesh being a cell
complex, and the neighbourhoods SHALL be the lattice, adjacency, radius, nearest, Delaunay, and coface neighbourhoods, a
radius measured in the metric of its space. Spaces and neighbourhoods of one field SHALL live in the
gallery code of that field.

#### Scenario: A Cayley graph
- **WHEN** a reviewer looks for `CayleySpace`
- **THEN** it lives in `shared.computer_science.automata` of the gallery, and no module of the core names it

### Requirement: Model parameters live on interactions
Every system of the gallery SHALL hold its model parameters on its interactions, as the `params` of a one-off
interaction or the arguments of an interaction class, and its elements SHALL hold only states. This SHALL hold for
the systems built on the general recipes, for agent models and for parameters that observables read.

#### Scenario: Parameters of a recipe system
- **WHEN** a user builds a system on `DynamicalSystem` of `shared.general.dynamics` with a model parameter `r`
- **THEN** `get_params()` lists it under the label of the interaction the recipe builds, and no element of the system
  holds `r`

#### Scenario: Parameter read by an observable
- **WHEN** an observable of a system reads a model parameter
- **THEN** it reads the parameter from its interaction, and `set_params` on the nested name of the interaction changes
  the observed value of the next run

#### Scenario: Parameter read by an agent rule
- **WHEN** a rule of an agent model reads a model parameter
- **THEN** it reads it with `system.get_parameter(name)` from the interaction that holds it

## REMOVED Requirements

### Requirement: Hamiltonian interactions generate rate laws
**Reason**: `HamiltonianInteraction` is shared code of the physics systems, which leaves the package for the gallery.
**Migration**: Import `HamiltonianInteraction` in a gallery script from `shared.physics.mechanics`, or write the rate
laws of Hamilton's equations with `Interaction` and `RateLaw`.
