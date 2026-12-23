## MODIFIED Requirements

### Requirement: Phase spaces are products of position and class axes
`PhaseSpace` SHALL be the product of a position lattice and one or more class axes, each a uniform grid over an
interval with zero-flux edges or a periodic grid. It SHALL be a lattice space, so an `Element` given it as its `space`
holds one value `x` per point of the product, and its laws are written for one point. The compile report SHALL hold a
phase space larger than its size limit, with the size it would take.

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
whose edges carry no inflow. Physics SHALL name this flux in its `AdvectionInteraction` of the gallery module
`shared.physics.fields`.

#### Scenario: Free streaming is exact
- **WHEN** a field without collisions streams on a periodic position lattice for time `t`
- **THEN** every class slice equals its initial profile shifted by `v t`, within the error of the scheme, and the
  total stays constant within 1e-12 relative error

#### Scenario: Zero drift leaves classes unchanged
- **WHEN** a spatially uniform field is advected along its class axis by a drift of zero
- **THEN** the field does not change

#### Scenario: Same trajectory as the physics realization
- **WHEN** a field streams once by an `Interaction` with the rate `-divergence(a f)` and once by the physics
  `AdvectionInteraction` of `shared.physics.fields` with the drift `a`
- **THEN** both trajectories are equal

### Requirement: Encounters run at every position
An `EncounterInteraction` of the gallery module `shared.general.kinetics` on phase-space fields SHALL pair classes at
the same position over the class axes. Without a field it SHALL redistribute the candidate linearly at a rate per class
with a kernel over destination classes. Both SHALL conserve the density at every position in the conservative outcome.

#### Scenario: Linear redistribution erases polarization
- **WHEN** a spatially uniform field over a periodic angle axis with polarization 0.8 evolves by a linear encounter
  whose kernel is a wrapped normal noise
- **THEN** the density stays constant within 1e-12 relative error, and the polarization decays exponentially at the
  rate given by the first Fourier coefficient of the noise

### Requirement: Collisions evaluate the binary collision integral
`EncounterInteraction` of the gallery module `shared.general.kinetics` with a `cross_section` SHALL evaluate the binary
collision integral of a declared cross-section over the interval class axes of a phase space. It SHALL conserve density
exactly and momentum and energy within the spectral accuracy of the method, and SHALL accept a factor of the local
density that scales the collision frequency. The compile report SHALL hold a collision on a phase space without
interval class axes.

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
- **THEN** the compile report holds a `law-space` issue whose fix declares interval axes, each a tuple
  `(name, size, low, high, False)`

## REMOVED Requirements

### Requirement: Simplex domains of class axes
**Reason**: `SimplexSpace` is code of `skcomplex.systems.social.cooperation`, which moves to the gallery.

**Migration**: The gallery script `docs/examples/social/cooperation/plot_trimorphic_multilevel_selection.py` defines
`SimplexSpace` and asserts its checks.
