## MODIFIED Requirements

### Requirement: Collisions evaluate the binary collision integral
`EncounterInteraction` with a `cross_section` SHALL evaluate the binary collision integral of a declared cross-section over the interval class
axes of a phase space. It SHALL conserve density exactly and momentum and energy within the spectral accuracy of the
method, and SHALL accept a factor of the local density that scales the collision frequency. The compile report SHALL
hold a collision on a phase space without interval class axes.

#### Scenario: BKW solution
- **WHEN** a spatially homogeneous field of Maxwell molecules in two velocity dimensions starts from the
  Bobylev-Krook-Wu profile and collides
- **THEN** the field matches the exact BKW solution within 1e-4 in the maximum norm at time 5, and its density stays
  constant within 1e-12 relative error

#### Scenario: Density factor speeds relaxation
- **WHEN** the same field collides once with a density factor of 2 and once without
- **THEN** the run with the factor reaches every intermediate state in half the time, within 1%

#### Scenario: Collision without velocity axes
- **WHEN** an `EncounterInteraction` with a `cross_section` targets a field on a position lattice with no class axis
- **THEN** the compile report holds a `law-space` issue whose fix declares interval axes, each a tuple `(name, size, low, high, False)`

### Requirement: Phase spaces are products of position and class axes
`PhaseSpace` SHALL be the product of a position lattice and one or more class axes, each a uniform grid over an
interval with zero-flux edges or a periodic grid. It SHALL be a lattice space, so a `NonnegativeElement`, or a
realization of it, given it as its `space` holds one value `x` per point of the product, and its laws are
written for one point. The compile report SHALL hold a phase space larger than its size limit, with the size it would
take.

#### Scenario: Size of a phase space
- **WHEN** a user creates a field over a periodic position lattice of 64 sites and a class axis of 128 points on
  `[-6, 6]`
- **THEN** the field holds 8192 values, and its initial values can be given as an array over position and class

#### Scenario: Periodic class axis
- **WHEN** a field over a periodic class axis of 32 angles is advected along that axis by a constant drift for one full
  turn
- **THEN** the profile returns to its initial values within the discretization error of the scheme

### Requirement: Advection streams and accelerates phase-space fields
The rate `-divergence(a f)` of a drift `a` times the field `f` SHALL carry a phase-space field along the position
axes at a drift that reads the class coordinates, and along the class axes at a drift that depends on position, class,
time, or other fields, in the field's discretization. Transport SHALL conserve the total on periodic axes and on axes
whose edges carry no inflow. Physics SHALL name this flux in its `AdvectionInteraction` of
`skcomplex.systems.physics.common.fields`.

#### Scenario: Free streaming is exact
- **WHEN** a field without collisions streams on a periodic position lattice for time `t`
- **THEN** every class slice equals its initial profile shifted by `v t`, within the error of the scheme, and the
  total stays constant within 1e-12 relative error

#### Scenario: Zero drift leaves classes unchanged
- **WHEN** a spatially uniform field is advected along its class axis by a drift of zero
- **THEN** the field does not change

#### Scenario: Same trajectory as the physics realization
- **WHEN** a field streams once by an `Interaction` with the rate `-divergence(a f)` and once by the physics
  `AdvectionInteraction` with the drift `a`
- **THEN** both trajectories are equal

### Requirement: Relaxation towards the maximum-entropy equilibrium conserves moments
`maximum_entropy` SHALL return the density on the class axes with the largest entropy whose discrete moments up to its
order equal those of the expression at every position, so an `Interaction` with the `RateLaw` of rate `(equilibrium - f) / time`
towards it conserves those moments to round-off.

#### Scenario: Conservation under BGK
- **WHEN** a spatially uniform field starting from two separated Maxwellians relaxes towards its maximum-entropy
  equilibrium for 50 relaxation times
- **THEN** the density, momentum, and energy stay constant within 1e-12 relative error, the field converges to the
  Maxwellian with those moments, and the discrete entropy `-Σ f log f` never decreases
