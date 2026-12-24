## MODIFIED Requirements

### Requirement: Reductions appear anywhere in interaction laws
An interaction law SHALL accept a reduction in any position of its value, including a denominator or the argument of
a function undefined at zero, and SHALL compile to the same values as the equivalent element law.

#### Scenario: Share of a group total
- **WHEN** an interaction bound to a group of 4 members with `x = 1, 2, 3, 4` declares
  `DynamicLaw(target=s.cells.x, rate=s.cells.x / count(over=s.cells))`
- **THEN** the system compiles, and the rate of member `i` is `x_i / 4`

#### Scenario: Weighted reduction in a denominator
- **WHEN** an interaction bound to a group declares
  `DynamicLaw(target=s.cells.x, rate=s.cells.x / total(s.cells.x, weights=W))` with a matrix `W` of positive entries
- **THEN** the system compiles on the NumPy and the Numba backends, and both drifts equal `x_i / sum_j W_ij x_j`

### Requirement: Plain roles bind group members
A plain role SHALL bind a member reference `group[i]`, and the interaction's laws SHALL read and change the states of
that member as those of a single element. A reference past the group's size SHALL raise a named role error that names
the interaction, the role, the reference, and the group size.

#### Scenario: Hub reads one site
- **WHEN** an interaction binds its plain role `site` to `sites[3]` of a group with `x = 0, 1, 2, 3, 4` and declares
  `DynamicLaw(target=s.hub.y, rate=s.site.x)`
- **THEN** the rate of `hub.y` is 3, the same as with a variadic role bound to `['sites[3]']`

#### Scenario: Member past the end
- **WHEN** a plain role binds `sites[7]` of a group of 5 members
- **THEN** compiling raises a named role error that names the interaction, the role, `sites[7]`, and the size 5

### Requirement: Time is continuous, discrete with a schedule, or absent
A system's time SHALL be continuous, discrete with a schedule, or absent. The schedules SHALL be synchronous, random
sequential, or ordered phases, which the solver takes per law label. Without a declared time, it SHALL be inferred from
the terms of the laws, and validation SHALL report an ambiguous inference. A system without time SHALL hold only static
laws, and solving it is specified by `add-static-models`.

#### Scenario: Inferred continuous time
- **WHEN** a system holds only dynamic laws with a `rate` and declares no time
- **THEN** its time is continuous

#### Scenario: Ordered phases
- **WHEN** the solver of a discrete-time system takes `phases` that place its laws, by their labels, in `produce`, then
  `trade`, then `consume`
- **THEN** every step runs the three phases in that order, each with its own rules

#### Scenario: Static system
- **WHEN** a system declared with static time holds a `DynamicLaw` with a `rate`
- **THEN** validation reports the law, since a static system holds only static laws

### Requirement: Laws are classified by their time semantics
Every law term SHALL derive from the term base `BaseTerm` and SHALL declare as class-level facts its kind, its class
among continuous, event, discrete, and constraint, and the traits the compiler and validation read. The classes of a
law's terms SHALL decide the time under which it is valid. A jump SHALL take an exponential clock, a `frequency` or a
`probability`, or any waiting-time distribution through `waiting`, and preparing SHALL reject a key of a jump that does
not belong to its clock.

#### Scenario: Renewal as a jump
- **WHEN** a jump of a `DynamicLaw` is given a Weibull waiting-time clock through `waiting`
- **THEN** the run reproduces the renewal process the former `Renewal` law produced, within the sampling error

#### Scenario: Noise convention on the law
- **WHEN** a `DynamicLaw` with a `noise` is declared with `noise_params={'convention': 'stratonovich'}`
- **THEN** the compiler adds the drift correction, as the former system argument did

#### Scenario: Every law shares the base
- **WHEN** the test suite lists the two public laws and every private law term
- **THEN** each public law derives from `BaseLaw`, and each term derives from `BaseTerm` and declares a kind and a
  class

#### Scenario: Option of the other clock
- **WHEN** a user prepares a system whose jump has a `waiting` clock and a `change`
- **THEN** preparing raises a named error that says `change` belongs to the exponential clock and `reset` to the
  waiting-time clock

### Requirement: Core packages mirror the system definition
The modelling packages of `skcomplex.components` SHALL be `elements`, `interactions`, `spaces`, and `laws`, beside
`skcomplex.systems`, each exporting the general components of one kind of building block of a system. A
recipe that serves some fields only SHALL live in the gallery, never in a modelling package.

#### Scenario: Components by kind
- **WHEN** a user imports `System`, `Element`, `Interaction`, `LatticeSpace`, and `DynamicLaw`
- **THEN** they come from `systems`, `components.elements`, `components.interactions`,
  `components.spaces`, and `components.laws`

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
- **THEN** it writes an `Interaction` whose law is a `DynamicLaw` with the `rate` `(goal - x) / time` or
  `D laplacian(u)`, with no class of its own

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
- **THEN** both come from `shared.general` of the gallery, built on the core `DynamicLaw` and `pairs`, and no
  field defines either again

### Requirement: States and parameters follow from the laws
A value of an element that some law changes SHALL be a state, and a value that no law changes SHALL be a parameter,
decided by `prepare` from the laws of the system.

#### Scenario: A particle at rest
- **WHEN** a system holds a particle with the values `x` and `m` and no interaction
- **THEN** preparing it finds no state, and `parameters_` lists `ball.x` and `ball.m`

#### Scenario: A particle under gravity
- **WHEN** the system adds a gravity interaction whose law is `DynamicLaw(target=x.diff(t, 2), rate=-g)`
- **THEN** `states_` lists `ball.x` and `ball.x'`, and `parameters_` lists `ball.m` and `gravity.g`

### Requirement: Derivatives, lags, and delays are written in Sage
A law SHALL be written in Sage, with every state a function of the time `t`: derivatives as `x.diff(t, k)`, past values
as `x(t=t - k)`, and delays as `x(t=t - tau)`. The library SHALL define no functions of its own for them, and the order
of a state SHALL be the highest derivative or lag its laws use.

#### Scenario: A pushed particle
- **WHEN** a user prepares a particle under gravity with the data `{"ball.x'": 1.5}` and simulates it
- **THEN** the run starts with the velocity 1.5, and `trajectory.get_values("ball.x'")` returns the velocity

#### Scenario: A difference equation with two lags
- **WHEN** an interaction returns `DynamicLaw(target=y, update=a * y(t=t - 1) + b * y(t=t - 2))`
- **THEN** the compiled map keeps two past values of `y`, and `states_` lists `economy.y`, `economy.y[-1]`, and
  `economy.y[-2]`

### Requirement: Interactions return laws of seven kinds
Interactions SHALL describe every change of state and every relation among states as a list of two laws, `DynamicLaw`
and `StaticLaw`, each written as a scikit-learn estimator with keyword-only fields that names the states it changes or
decides. Every field SHALL accept a symbolic expression or a Python callable for the values the engine evaluates
numerically. Elements SHALL return no laws.

#### Scenario: Symbolic rate law
- **WHEN** an interaction returns `DynamicLaw(target=s.prey.n, rate=-s.a * s.predator.n * s.prey.n)`
- **THEN** the compiled system includes that term in the time derivative of the prey count

#### Scenario: Callable jump change
- **WHEN** the `change` of a jump of a `DynamicLaw` is a callable of the current values
- **THEN** each firing applies the change the callable returns

#### Scenario: Only interactions return laws
- **WHEN** a user writes an element class whose `_prepare` sets `laws_`
- **THEN** preparing a system with it raises a named error that asks for an interaction

### Requirement: Components are prepared against their context
Elements, interactions, spaces, neighbourhoods, and systems SHALL derive from `BaseComponent`, which gives `label`,
parameters, cloning, tags, and `prepare(context)`, and no `run`. An interaction SHALL implement `_prepare` against the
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

### Requirement: The core holds the building blocks of general systems
Every component of the core SHALL be a building block that general systems of several fields are built from. A law that
one field needs SHALL live in the gallery code of that field with the solver that lowers it, built on the public engine
bases, and the engine core SHALL key only on the terms of the two laws.

#### Scenario: A field law with its solver
- **WHEN** the gallery script `docs/examples/physics/criticality/plot_sandpile.py` simulates a sandpile with its
  cascade law
- **THEN** the law and its solver live in the gallery, and no module of the core names them

### Requirement: Laws are values that interactions state
A law SHALL be written as a scikit-learn estimator whose parameters are its keyword-only fields, among them a label
that solvers and trajectories name it by, with no `prepare` or `run`, and the components SHALL be elements,
interactions, spaces, and systems.

#### Scenario: A law is no component
- **WHEN** a test lists the public classes of `skcomplex.components` that derive from `BaseComponent`
- **THEN** none is a law

### Requirement: Spatial operators are functions that laws call
Spatial operators, such as `laplacian`, `divergence`, and `gradient`, and the reductions over the neighbours of a member
SHALL be public functions that laws call on states, and SHALL NOT be interactions.

#### Scenario: Heat equation
- **WHEN** an interaction returns `DynamicLaw(target=s.target.T, rate=s.D * laplacian(s.target.T))` for an element
  placed on a mesh
- **THEN** the system compiles to the discretised heat equation of that mesh

### Requirement: The network changes by updates on its edges
A change of the structure of a network space SHALL be written as jumps or updates of `DynamicLaw`s on the counts of its
edges, read as `s.edge(a, b)`, returned by an ordinary interaction.

#### Scenario: Rewiring
- **WHEN** an interaction with the binding `'pairs'` returns a jump that subtracts 1 from `s.edge(s.i, s.j)` between
  disagreeing nodes and adds 1 to `s.edge(s.i, s.k)` for a random node `k`
- **THEN** the network of the trajectory changes during the run, and no dedicated topology class is used
