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
- **THEN** it uses an `Interaction` with `DynamicLaw(target=s.target.x.diff(s.t, 2), rate=F / m)`, and the second
  derivative of `x` is `F / m`

### Requirement: Conservation and diffusion on fields
A conservation law SHALL be an `Interaction` whose `DynamicLaw` changes a conserved state of a field at the `rate` of
minus the `divergence` of a flux and a source, by a finite-volume numerical flux, or by the field's own divergence
operator on spectral and finite-difference fields. Advection SHALL be such a law with the flux of a drift field times
the state. Diffusion SHALL be a `DynamicLaw` with the `rate` `D laplacian(u)`. The core SHALL have no advection or
diffusion class.

#### Scenario: Conserved total
- **WHEN** a state diffuses on a periodic field by a `DynamicLaw` with the `rate` `D laplacian(u)`
- **THEN** its total stays constant and its profile matches the heat kernel

### Requirement: Coupled conservation laws
The conservation laws of several states of one field, from any interactions, SHALL form one system whose numerical flux
reads the wave speeds of all of them, and a flux SHALL read parameters and states that vary across the cells.

#### Scenario: Coupled conservation laws
- **WHEN** the depth and the discharge of shallow water are conserved by two interactions whose `DynamicLaw`s have the
  `rate` of minus the `divergence` of their fluxes
- **THEN** the trajectory equals that of the two flux laws of one element, and the total depth stays constant

#### Scenario: Advection by a drift field
- **WHEN** an `Interaction` with a `DynamicLaw` whose `rate` is minus the `divergence` of the flux `a u` carries a state
  on a periodic field
- **THEN** it gives the trajectory of the conservation law of the flux `a u`, and the total stays constant

### Requirement: Transfer flows and pairings
A labelled `DynamicLaw` flow, such as `DynamicLaw(target={s.a: -1, s.b: +1}, rate=f, label='adoption')`, SHALL report
every symbolic leg as a flow under its name, under the element when the transfer moves a quantity within one element
and under the interaction otherwise. Its agent form SHALL pair agents into disjoint pairs of neighbours, and SHALL pair
with a fallback group in a step in which no target member lives.

#### Scenario: Named flows keep their reporters
- **WHEN** a Bass diffusion system built from a market element moves adopters by a labelled `DynamicLaw` flow within
  the market with `label='adoption'`
- **THEN** the trajectory records the flow as `market.adoption`, as when the market declared the transfer itself

#### Scenario: Disjoint neighbour pairs
- **WHEN** traders on a grid barter with `pairing='neighbor-pairs'`
- **THEN** every trader is in at most one pair a step, and the two traders of a pair stand in neighbouring cells

#### Scenario: Fallback group
- **WHEN** a transfer pays a random member of a group that has no living member and names a `fallback` group
- **THEN** a random member of the fallback group receives the amount

### Requirement: Source sets and sign steps
A `DynamicLaw` whose `update` draws at random SHALL move a state from a set of source values or from the values a
condition on the value accepts, given as the `source` of its `update_params`. A step of a state of discrete time by
the sign of a signal, within bounds, SHALL be a `DynamicLaw` whose `update` is
`clip(x (1 + step sign(signal)), lower, upper)` or `clip(x + step sign(signal), lower, upper)`, and the core SHALL have
no sign-step class.

#### Scenario: Separation from any employer
- **WHEN** a transition moves the employer of a worker to `-1` from the source `lambda value: value >= 0`
- **THEN** every employed worker loses its job at the probability, whichever firm employs it

#### Scenario: Price search by trial and error
- **WHEN** a shop's price steps by a `DynamicLaw` whose `update` is `clip(x (1 + adjustment sign(direction)),
  unit_cost, upper)`
- **THEN** the price moves by the relative step in the direction, never below the unit cost

### Requirement: Agent and symbolic lowering
A general class whose operation agent systems use SHALL lower to agent rules in its agent form, with functions of the
agent and the system view, and to symbolic laws in its symbolic form, chosen by a `form` argument.

#### Scenario: Choice reading history
- **WHEN** an agent system's logit choice reads the payoffs the system recorded in earlier rounds
- **THEN** it uses `ChoiceInteraction` of `shared.general.agents` with a utility of the agent and the system
  view, which lowers to a core `DynamicLaw` whose `update` is the rule the members of its target run

### Requirement: Core names carry no field vocabulary
Core classes, arguments, specs, and law utilities SHALL use the vocabulary of the operation, and a field's vocabulary
SHALL appear only in thin subclasses in the gallery.

#### Scenario: Sampling an objective
- **WHEN** a user samples a function that is not an energy with the `objective` of a `StaticLaw` run by
  `MetropolisSolver`
- **THEN** moves are accepted from the change of the objective, with no `temperature` or `energy` argument in the core

#### Scenario: Physics keeps its words
- **WHEN** a statistical mechanics system sweeps the `temperature` of its thin sampling subclass
- **THEN** the subclass gives the core an intensity of one over the temperature

### Requirement: Transfers, groupings, and topology
Labelled `DynamicLaw` flows and the changes of its jumps SHALL move amounts between members, cells, sources, and sinks.
An `Interaction` with `along=RandomPartition(k)` SHALL draw groups every step. The core `pairs` SHALL pair the members
of agent groups inside the rules of a step. Jumps on the counts of edges and through the role `created` SHALL add,
remove, and rewire nodes and edges. Movement, birth and death, matching, and feedback SHALL be realizations in the
gallery.

#### Scenario: Growth from outside a network
- **WHEN** a jump that names the role `created` fires with the `probability` `p` per step, sets the values of the new
  node from draws in its `reset`, and adds edges from the new node to `j` with a weight of `s.j.degree /
  reduction(s.j.degree)`
- **THEN** one node joins per step with its edges, as in Barabási-Albert growth, and every new node takes its own draw

#### Scenario: Galam groups
- **WHEN** a Galam discussion system built from a group and an update law draws groups of three every step
- **THEN** it uses an `Interaction` with `along=RandomPartition(3)`, and the majority of every group wins as before the
  change

#### Scenario: Agent recipes leave the core
- **WHEN** a user imports `MovementInteraction`, `BirthDeathInteraction`, or `MatchingInteraction` from
  `skcomplex.components.interactions`
- **THEN** the import fails with `ImportError`, since the project ships no alias for a moved class

### Requirement: Bilinear encounters, crossings, impulses, and sampling
`BilinearLaw` SHALL give the gain and loss of encounters of densities over activity classes. An event of a `DynamicLaw`
SHALL reset states or end the run when its `when` crosses zero, and periodic impulses SHALL be events at
`periodic_guard(t, period, start, count)`. A `StaticLaw` objective run by a sampling solver SHALL run Monte Carlo sweeps
of moves accepted from its change. Objectives over blocks of sites SHALL be field interactions.

#### Scenario: Integrate and fire
- **WHEN** a state integrates a constant input and a crossing resets it at a threshold
- **THEN** it fires with the closed-form period

#### Scenario: Ising magnetization
- **WHEN** `MetropolisSolver` samples the `StaticLaw` objective of a square-lattice Ising energy well below the
  critical temperature
- **THEN** the absolute magnetization exceeds 0.9

#### Scenario: Periodic impulses by a guard
- **WHEN** an event whose `when` is `periodic_guard(t, 2.0, 1.0, 3)` adds 1 to a state over a run to 10
- **THEN** it fires at 1, 3, and 5 only, an impulse at the initial time does not fire, and without a count it fires
  at every period to the end

#### Scenario: Impulses at given times
- **WHEN** an event has the `when` `t - 2.5`
- **THEN** it fires once at 2.5

#### Scenario: Sampling takes no special scores
- **WHEN** a user passes a row, region, or holonomy score to a core sampling solver
- **THEN** checking it raises a `ValidationError` that names the symbolic objective, and the scores live with the
  interactions of the fields

### Requirement: Jumps and transitions
The jumps of a `DynamicLaw` SHALL change states by signed amounts at a `frequency`, with a `probability` per step, or
after drawn `waiting` times, and SHALL then reset scalar or vector states. A reaction SHALL be a jump whose `change` is
its stoichiometric vector, realized in `shared.general.reactions` of the gallery. A random `update` SHALL move a
discrete state by a rate, a probability, a condition, or a matrix, after an optional residence time.

#### Scenario: Stoichiometric jumps
- **WHEN** a jump adds `{S: -1, I: +1}` at the frequency `beta S I` and another adds `{I: -1, R: +1}` at the
  frequency `gamma I`, with 100,000 units
- **THEN** the jump means follow the solution of the rate equations within 2 percent, and `S + I + R` stays constant

#### Scenario: Epidemic threshold
- **WHEN** a contact process runs on a square lattice below and above its critical spreading rate
- **THEN** the active fraction dies out below it and stays positive above it

### Requirement: Rates, relaxation, and Lagrangians
An `Interaction` with a `DynamicLaw` SHALL add its `rate` to the highest derivative of a state of any order, with an
optional `noise`, and a relaxation SHALL be one with the `rate` `(goal - x) / time`. `EulerLagrangeInteraction` of
`shared.general.mechanics` SHALL give the equations of motion of a Lagrangian with dissipation and forcing.

#### Scenario: Ornstein-Uhlenbeck variance
- **WHEN** an `Interaction` with a `DynamicLaw` of `rate` `-theta x` and `noise` `sigma` runs long
- **THEN** the variance of its state is `sigma**2 / (2 theta)` within 5 percent

#### Scenario: No relaxation class
- **WHEN** a user lists `skcomplex.components.interactions`
- **THEN** it holds no relaxation, diffusion, advection, impulse, sign-step, or reinforcement class

### Requirement: Maps and local rules
A `DynamicLaw` SHALL set the next value of a state to a function of the namespace through `update`, or add it through
`increment`, updated synchronously, sequentially, or in random order by the schedule its solver takes, and
reinforcement of option scores SHALL be one. With a `neighborhood` in its `update_params` it SHALL update cells from
their ordered neighbourhoods by a table, a totalistic rule, or a function.

#### Scenario: Logistic map
- **WHEN** an `Interaction` with a `DynamicLaw` whose `update` is `r x (1 - x)` iterates at `r = 3.2`
- **THEN** the state settles on the closed-form 2-cycle

### Requirement: Agent rules run member by member
An agent rule of an interaction SHALL be able to name the role whose members run it, so every member runs it in its own
activation after the rules of its element and the member rules of the interactions listed before it. The solver SHALL
take the schedule `'member'` for this, keyed by the label of the law of a movement, a transfer, a life cycle, a
transition, or a map.

#### Scenario: Walker infects the cell it reaches
- **WHEN** a walker's movement, a cell transition from sick to healthy walkers, and a death transition after a residence
  run under the schedule `'member'` that the solver takes for their labels
- **THEN** a walker infected earlier in a step walks on and infects the cell it reaches in the same step, as one rule of
  the walker did

### Requirement: Relaxation runs cascades until the lattice is stable
A `DynamicLaw` whose `update` uses the operator `relax` SHALL run its drive laws once per step, then its relaxing laws
until the lattice is stable, recording every cascade as an event. Threshold toppling SHALL be a realization of its
field.

#### Scenario: Sandpile avalanches
- **WHEN** grains drop on a 50 by 50 lattice with redistribution to four neighbours, through the
  `TopplingInteraction` of `shared.physics.avalanches` on `relax`
- **THEN** the avalanche sizes follow a power law over two decades

### Requirement: Pair coupling within a cutoff
With `within`, an `Interaction` SHALL give the same reduction for every pair within a cutoff, or take minus the gradient
of the pair energy `objective` of a `StaticLaw`. The zones of an agent flock SHALL be a realization of the field that
uses them.

#### Scenario: Pair coupling is the pair interaction
- **WHEN** a user builds `Interaction('lj', among='gas', within=Neighborhood('radius', {'radius': 2.5}), laws=lambda s:
  [StaticLaw(objective=V)])` with a pair energy `V`
- **THEN** it adds minus the gradient of the energy to every member of every pair within the cutoff, and the LAMMPS
  solver lowers it to a pair style as before

### Requirement: Agent rules act within a cell
Transitions SHALL also run under the sequential and random-sequential schedules that the solver takes for their laws in
the agent form, and SHALL let a member act on the members of its cell. Transfers SHALL let an actor draw partners of its
cell, remove the eaten member, and move amounts into the site of a field at its cell.

#### Scenario: Wolf eats a sheep of its cell
- **WHEN** a transfer from sheep to wolves pairs every wolf with one random sheep of its cell and removes it
- **THEN** every wolf with a sheep in its cell gains its energy and the sheep is gone
