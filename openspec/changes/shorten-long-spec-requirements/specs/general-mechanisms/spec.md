## REMOVED Requirements

### Requirement: Rates, relaxation, gradients, and Lagrangians
**Reason**: Its text was longer than strict validation allows, so it is split into "Rates, relaxation, and Lagrangians", and "Gradient interactions descend a potential", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Maps, local rules, and cascades
**Reason**: Its text was longer than strict validation allows, so it is split into "Maps and local rules", and "Relaxation runs cascades until the lattice is stable", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Coupling over structures
**Reason**: Its text was longer than strict validation allows, so it is split into "Coupling along structures", and "Pair coupling within a cutoff", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Agent interactions run member by member
**Reason**: Its text was longer than strict validation allows, so it is split into "Agent rules run member by member", "Agent rules act within a cell", and "Movements look along lattice directions", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

## ADDED Requirements

### Requirement: Rates, relaxation, and Lagrangians
An `Interaction` with a `RateLaw` SHALL add a rate to the highest derivative of a state of any order, with an optional
`NoiseLaw`, and a relaxation SHALL be one with the rate `(goal - x) / time`.
`EulerLagrangeInteraction` SHALL give the equations of motion of a Lagrangian with dissipation and forcing.

#### Scenario: Ornstein-Uhlenbeck variance
- **WHEN** an `Interaction` with the `RateLaw` of rate `-theta x` and the `NoiseLaw` of `sigma` runs long
- **THEN** the variance of its state is `sigma**2 / (2 theta)` within 5 percent

#### Scenario: No relaxation class
- **WHEN** a user lists `skcomplex.core.components.interactions`
- **THEN** it holds no relaxation, diffusion, advection, impulse, sign-step, or reinforcement class

### Requirement: Maps and local rules
An `UpdateLaw` SHALL set the next value of a state to a function of the namespace, or add it, updated synchronously,
sequentially, or in random order, and reinforcement of option scores SHALL be one. With a `neighborhood` it SHALL
update cells from their ordered neighbourhoods by a table, a totalistic rule, or a function.

#### Scenario: Logistic map
- **WHEN** an `Interaction` with an `UpdateLaw` iterates `r x (1 - x)` at `r = 3.2`
- **THEN** the state settles on the closed-form 2-cycle

### Requirement: Coupling along structures
An `Interaction` with `among` and `along` SHALL give every member a reduction, by sum, mean, maximum, minimum,
normalized mean, or circular mean, over its neighbours, its group, a separate group, or the next member, of a function
of both members, the edge, the parameters, and the time, weighted, lagged, and delayed, added to a rate or combined
into the next value.

#### Scenario: Kuramoto synchronization
- **WHEN** 500 phase oscillators with sine coupling above the critical strength run on a complete graph
- **THEN** the order parameter exceeds 0.8 after the transient

#### Scenario: Vicsek alignment
- **WHEN** members align their headings within a radius by the map form at low noise
- **THEN** the polar order parameter exceeds 0.9

#### Scenario: Coupling to a separate population
- **WHEN** a group of oscillators couples by the mean sine of the phase differences to every member of a second group
- **THEN** every rate equals the direct mean over the second group, and the second group does not move

#### Scenario: Bounded confidence
- **WHEN** members take the normalized mean of the states within a distance, themselves included, weighted by an
  indicator of that distance
- **THEN** every next value equals the direct mean of the members within the distance

#### Scenario: Map reading parameters and time
- **WHEN** the map form combines the member's state, a parameter, and the time with the mean of its neighbours
- **THEN** every next value equals the direct evaluation of the combination

### Requirement: Agent rules run member by member
An agent rule of an interaction SHALL be able to name the role whose members run it, so every member runs it in its own
activation after the rules of its element and the member rules of the interactions listed before it. Movement,
transfer, life cycle, transition, and map SHALL take the schedule `'member'` for this.

#### Scenario: Walker infects the cell it reaches
- **WHEN** a walker's movement, a cell transition from sick to healthy walkers, and a death transition after a residence
  run under the schedule `'member'`
- **THEN** a walker infected earlier in a step walks on and infects the cell it reaches in the same step, as one rule of
  the walker did

### Requirement: Gradient interactions descend a potential
`GradientInteraction` SHALL move states down the gradient of a potential, as a gradient flow on states of order 1, as
Newtonian motion on states of order 2, and variationally and conserved on fields.

#### Scenario: Gradient flow and Newtonian motion
- **WHEN** one `GradientInteraction` with a harmonic potential acts on a state of order 1 and on a state of order 2
- **THEN** the first decays exponentially and the second oscillates with the harmonic period

### Requirement: Relaxation runs cascades until the lattice is stable
An `UpdateLaw` of the operator `relax` SHALL run its drive laws once per step, then its relaxing laws until the lattice
is stable, recording every cascade as an event. Threshold toppling SHALL be a realization of its field.

#### Scenario: Sandpile avalanches
- **WHEN** grains drop on a 50 by 50 lattice with redistribution to four neighbours, through the physics
  `TopplingInteraction` on `relax`
- **THEN** the avalanche sizes follow a power law over two decades

### Requirement: Pair coupling within a cutoff
With `within`, an `Interaction` SHALL give the same reduction for every pair within a cutoff, or take minus the gradient
of a pair energy `ObjectiveLaw`. The zones of an agent flock SHALL be a realization of the field that uses them.

#### Scenario: Pair coupling is the pair interaction
- **WHEN** a user builds `Interaction('lj', among='gas', within=Neighborhood('radius', {'radius': 2.5}), laws=lambda s:
  [ObjectiveLaw(V)])` with a pair energy `V`
- **THEN** it adds minus the gradient of the energy to every member of every pair within the cutoff, and the LAMMPS
  solver lowers it to a pair style as before

### Requirement: Agent rules act within a cell
Transitions SHALL also take the sequential and random-sequential schedules in the agent form, and SHALL let a member act
on the members of its cell. Transfers SHALL let an actor draw partners of its cell, remove the eaten member, and move
amounts into the site of a field at its cell.

#### Scenario: Wolf eats a sheep of its cell
- **WHEN** a transfer from sheep to wolves pairs every wolf with one random sheep of its cell and removes it
- **THEN** every wolf with a sheep in its cell gains its energy and the sheep is gone

### Requirement: Movements look along lattice directions
The best step of a movement SHALL look along the directions of a lattice up to a vision.

#### Scenario: Forager in sight of sugar
- **WHEN** a best step with a vision of 3 scores the cells by their sugar
- **THEN** the agent moves to the richest cell up to 3 cells along an axis, the nearest among ties
