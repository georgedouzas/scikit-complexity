## MODIFIED Requirements

### Requirement: Core classes name operations
The core SHALL provide one general element or interaction per mathematical operation that systems use. Each SHALL take
the roles it binds, the names of the states it reads and changes, the functions that define it, and its variant as a
named argument. No core class, argument, or variant SHALL name a quantity of a field, such as a force, a position, a
velocity, a mass, a price, an infection, an energy, or a harvest.

#### Scenario: Field terms are rejected
- **WHEN** the field-term test checks the public names of `skcomplex.components`
- **THEN** none of them contains a field term

#### Scenario: A force is a rate
- **WHEN** a system adds a constant force `F` to a particle whose position `x` is a state of order 2 with mass `m`
- **THEN** it uses an `Interaction` with `RateLaw(s.target.x.diff(s.t, 2), F / m)`, and the second derivative of `x`
  is `F / m`

### Requirement: Divisors, Hurst indices, and summed Lagrangians
A divisor SHALL be the name of a state or parameter of the moving member or an expression of them, and a gradient SHALL
take one divisor per moving state. The Hurst index of a fractional noise SHALL be a number or a parameter. The equations
of one coordinate from several `EulerLagrangeInteraction`s of `shared.general.mechanics` SHALL add, so that their
Lagrangians sum.

#### Scenario: Divisors per state
- **WHEN** a `GradientInteraction` of `shared.general.gradients` joins two coordinates of one element by a spring, each
  divided by its own mass
- **THEN** the momentum of the two coordinates stays constant

#### Scenario: Summed Lagrangians
- **WHEN** two pendulums each have an `EulerLagrangeInteraction` and a third one holds only the energy of a spring
  between them
- **THEN** the angles follow the equations of motion of the sum of the three Lagrangians

### Requirement: Transfer flows and pairings
A labelled `RateLaw` flow, such as `RateLaw({s.a: -1, s.b: +1}, f, label='adoption')`, SHALL report every symbolic leg
as a flow under its name, under the element when the transfer moves a quantity within one element and under the
interaction otherwise. Its agent form SHALL pair agents into disjoint pairs of neighbours, and SHALL pair with a
fallback group in a step in which no target member lives.

#### Scenario: Named flows keep their reporters
- **WHEN** a Bass diffusion system built from a market element moves adopters by a labelled `RateLaw` flow within the
  market with `label='adoption'`
- **THEN** the trajectory records the flow as `market.adoption`, as when the market declared the transfer itself

#### Scenario: Disjoint neighbour pairs
- **WHEN** traders on a grid barter with `pairing='neighbor-pairs'`
- **THEN** every trader is in at most one pair a step, and the two traders of a pair stand in neighbouring cells

#### Scenario: Fallback group
- **WHEN** a transfer pays a random member of a group that has no living member and names a `fallback` group
- **THEN** a random member of the fallback group receives the amount

### Requirement: Source sets and sign steps
An `UpdateLaw` with a random draw SHALL move a state from a set of source values or from the values a condition on the
value accepts. A step of a state of discrete time by the sign of a signal, within bounds, SHALL be an `UpdateLaw` whose
value is `clip(x (1 + step sign(signal)), lower, upper)` or `clip(x + step sign(signal), lower, upper)`, and the
core SHALL have no sign-step class.

#### Scenario: Separation from any employer
- **WHEN** a transition moves the employer of a worker to `-1` from the source `lambda value: value >= 0`
- **THEN** every employed worker loses its job at the probability, whichever firm employs it

#### Scenario: Price search by trial and error
- **WHEN** a shop's price steps by an `UpdateLaw` whose value is `clip(x (1 + adjustment sign(direction)), unit_cost,
  upper)`
- **THEN** the price moves by the relative step in the direction, never below the unit cost

### Requirement: Agent and symbolic lowering
A general class whose operation agent systems use SHALL lower to agent rules in its agent form, with functions of the
agent and the system view, and to symbolic laws in its symbolic form, chosen by a `form` argument.

#### Scenario: Choice reading history
- **WHEN** an agent system's logit choice reads the payoffs the system recorded in earlier rounds
- **THEN** it uses `ChoiceInteraction` of `shared.general.agents` with a utility of the agent and the system
  view, which lowers to a core `UpdateLaw` with a rule

### Requirement: Core names carry no field vocabulary
Core classes, arguments, specs, and law utilities SHALL use the vocabulary of the operation, and a field's vocabulary
SHALL appear only in thin subclasses in the gallery.

#### Scenario: Sampling an objective
- **WHEN** a user samples a function that is not an energy with an `ObjectiveLaw` run by `MetropolisSolver`
- **THEN** moves are accepted from the change of the objective, with no `temperature` or `energy` argument in the core

#### Scenario: Physics keeps its words
- **WHEN** a statistical mechanics system sweeps the `temperature` of its thin sampling subclass
- **THEN** the subclass gives the core an intensity of one over the temperature

### Requirement: Operator dynamics are named for their mathematics
The core and the engine SHALL name linear operator dynamics on tensor products by the operation, with no quantum
vocabulary in their class names, and physics SHALL keep its quantum vocabulary in `shared.physics.quantum` of the
gallery.

#### Scenario: Quantum system
- **WHEN** a user runs a quantum system of the gallery
- **THEN** it compiles with the operator compiler and gives the trajectory it gave before

#### Scenario: Core names
- **WHEN** the class names of `skcomplex.components`, `skcomplex.engine`, and `skcomplex.analysis` are searched for
  `Quantum`
- **THEN** none is found

### Requirement: Transfers, groupings, and topology
Labelled `RateLaw` flows and `JumpLaw` change maps SHALL move amounts between members, cells, sources, and sinks.
An `Interaction` with `along=RandomPartition(k)` SHALL draw groups every step. The core `pairs` SHALL pair the members
of agent groups inside the rules of a step. An `UpdateLaw` of a network change SHALL add, remove, and rewire nodes
and edges. Movement, birth and death, matching, and feedback SHALL be realizations in the gallery.

#### Scenario: Growth from outside a network
- **WHEN** an `UpdateLaw('add-node', p)` adds nodes without a target, with values drawn from the generator
- **THEN** one node joins per step with its edges, as in Barabási-Albert growth, and every new node takes its own draw

#### Scenario: Galam groups
- **WHEN** a Galam discussion system built from a group and an update law draws groups of three every step
- **THEN** it uses an `Interaction` with `along=RandomPartition(3)`, and the majority of every group wins as before the
  change

#### Scenario: Agent recipes leave the core
- **WHEN** a user imports `MovementInteraction`, `BirthDeathInteraction`, or `MatchingInteraction` from
  `skcomplex.components.interactions`
- **THEN** the import fails with `ImportError`, since the project ships no alias for a moved class

### Requirement: Structural elements
The core SHALL provide the structural element `Element`, whose `size` makes a group, whose `space` makes a field, and
whose `values` declare an element without a class, and no element that only fixes the values of `Element`. A
compartment, a density, a species, or a population SHALL be `NonnegativeElement` of `shared.general.elements`
or a field subclass that keeps the state `x`. The engine SHALL read the values of elements, never these classes.

#### Scenario: Elements of one state leave the core
- **WHEN** a user imports `NonnegativeElement` or `PointElement` from `skcomplex.components.elements`
- **THEN** the import fails with `ImportError`, and both import from `shared.general.elements` of the gallery

#### Scenario: Former elements are gone
- **WHEN** a user imports an element of one compartment or one density from `skcomplex.components.elements`
- **THEN** the import fails with `ImportError`, since the project ships no alias for a removed class

### Requirement: Jumps and transitions
An `Interaction` with a `JumpLaw` SHALL change states by signed amounts at a rate, with a probability per step, or after
drawn waiting times, and SHALL then reset scalar or vector states. A reaction SHALL be a jump whose changes are its
stoichiometric vector, realized in `shared.general.reactions` of the gallery. An `UpdateLaw` with a random draw SHALL
move a discrete state by a rate, a probability, a condition, or a matrix, after an optional residence time.

#### Scenario: Stoichiometric jumps
- **WHEN** a `JumpLaw` adds `{S: -1, I: +1}` at the rate `beta S I` and another adds `{I: -1, R: +1}` at the
  rate `gamma I`, with 100,000 units
- **THEN** the jump means follow the solution of the rate equations within 2 percent, and `S + I + R` stays constant

#### Scenario: Epidemic threshold
- **WHEN** a contact process runs on a square lattice below and above its critical spreading rate
- **THEN** the active fraction dies out below it and stays positive above it

### Requirement: Rates, relaxation, and Lagrangians
An `Interaction` with a `RateLaw` SHALL add a rate to the highest derivative of a state of any order, with an optional
`NoiseLaw`, and a relaxation SHALL be one with the rate `(goal - x) / time`. `EulerLagrangeInteraction` of
`shared.general.mechanics` SHALL give the equations of motion of a Lagrangian with dissipation and forcing.

#### Scenario: Ornstein-Uhlenbeck variance
- **WHEN** an `Interaction` with the `RateLaw` of rate `-theta x` and the `NoiseLaw` of `sigma` runs long
- **THEN** the variance of its state is `sigma**2 / (2 theta)` within 5 percent

#### Scenario: No relaxation class
- **WHEN** a user lists `skcomplex.components.interactions`
- **THEN** it holds no relaxation, diffusion, advection, impulse, sign-step, or reinforcement class

### Requirement: Relaxation runs cascades until the lattice is stable
An `UpdateLaw` of the operator `relax` SHALL run its drive laws once per step, then its relaxing laws until the lattice
is stable, recording every cascade as an event. Threshold toppling SHALL be a realization of its field.

#### Scenario: Sandpile avalanches
- **WHEN** grains drop on a 50 by 50 lattice with redistribution to four neighbours, through the
  `TopplingInteraction` of `shared.physics.avalanches` on `relax`
- **THEN** the avalanche sizes follow a power law over two decades

## REMOVED Requirements

### Requirement: Field cases are subclasses
**Reason**: Field cases live with the systems, which leave the package for the gallery, so the library holds no field
case.
**Migration**: A field case shared by several scripts lives in `shared.<field>` or `shared.general` of the gallery, as
`LennardJonesInteraction` in `shared.physics.particles`.

### Requirement: Gradient interactions descend a potential
**Reason**: `GradientInteraction` is a general realization of `skcomplex.systems.general`, which leaves the package for
the gallery.
**Migration**: Import `GradientInteraction` in a gallery script from `shared.general.gradients`, or copy it into your
own code.
