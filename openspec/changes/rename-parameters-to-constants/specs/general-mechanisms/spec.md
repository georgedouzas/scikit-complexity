## MODIFIED Requirements

### Requirement: Divisors, Hurst indices, and summed Lagrangians
A divisor SHALL be the name of a state or constant of the moving member or an expression of them, and a gradient SHALL
take one divisor per moving state. The Hurst index of a fractional noise SHALL be a number or a constant. The equations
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

### Requirement: Coupled conservation laws
The conservation laws of several states of one field, from any interactions, SHALL form one system whose numerical flux
reads the wave speeds of all of them, and a flux SHALL read constants and states that vary across the cells.

#### Scenario: Coupled conservation laws
- **WHEN** the depth and the discharge of shallow water are conserved by two interactions whose `DynamicLaw`s have the
  `rate` of minus the `divergence` of their fluxes
- **THEN** the trajectory equals that of the two flux laws of one element, and the total depth stays constant

#### Scenario: Advection by a drift field
- **WHEN** an `Interaction` with a `DynamicLaw` whose `rate` is minus the `divergence` of the flux `a u` carries a state
  on a periodic field
- **THEN** it gives the trajectory of the conservation law of the flux `a u`, and the total stays constant

### Requirement: Coupling along structures
An `Interaction` with `among` and `along` SHALL give every member a reduction, by sum, mean, maximum, minimum,
normalized mean, or circular mean, over its neighbours, its group, a separate group, or the next member, of a function
of both members, the edge, the constants, and the time, weighted, lagged, and delayed, added to a rate or combined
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
- **WHEN** the map form combines the member's state, a constant, and the time with the mean of its neighbours
- **THEN** every next value equals the direct evaluation of the combination
